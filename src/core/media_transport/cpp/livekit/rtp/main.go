// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	neturl "net/url"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/livekit/protocol/livekit"
	"github.com/livekit/protocol/logger"
	lksdk "github.com/livekit/server-sdk-go/v2"
	"github.com/livekit/server-sdk-go/v2/pkg/samplebuilder"
	"github.com/pion/rtp"
	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"
)

const maxAU = 16 * 1024 * 1024

var log *slog.Logger

type accessUnit struct {
	data, user         []byte
	flags, id          uint32
	timestamp, arrival uint64
}

// LiveKit's public packet trailer: XOR-encoded TLVs, length byte, then LKTS.
func stripTrailer(data []byte) (accessUnit, error) {
	a := accessUnit{data: data}
	if len(data) < 5 || string(data[len(data)-4:]) != "LKTS" {
		return a, nil
	}
	n := int(data[len(data)-5] ^ 255)
	if n < 5 || n > len(data) {
		return a, errors.New("invalid trailer length")
	}
	b := append([]byte(nil), data[len(data)-n:len(data)-5]...)
	for i := range b {
		b[i] ^= 255
	}
	for len(b) > 0 {
		if len(b) < 2 || int(b[1])+2 > len(b) {
			return a, errors.New("truncated trailer TLV")
		}
		tag, n := b[0], int(b[1])
		v := b[2 : 2+n]
		b = b[2+n:]
		switch tag {
		case 1:
			if n != 8 {
				return a, errors.New("invalid timestamp TLV")
			}
			a.timestamp = binary.BigEndian.Uint64(v)
			a.flags |= 4
		case 2:
			if n != 4 {
				return a, errors.New("invalid identity TLV")
			}
			a.id = binary.BigEndian.Uint32(v)
			a.flags |= 8
		case 3:
			a.user = append([]byte(nil), v...)
		}
	}
	a.data = data[:len(data)-n]
	return a, nil
}

// SampleBuilder emits NAL partitions; only the RTP marker completes an H.264 AU.
type assembler struct {
	dep       codecs.H264Packet
	data      []byte
	timestamp uint32
	next      uint16
	have      bool
	invalid   bool
}

func (a *assembler) push(p *rtp.Packet) ([]byte, bool, error) {
	lost := a.have && p.SequenceNumber != a.next
	if a.have && p.Timestamp != a.timestamp && len(a.data) > 0 {
		lost = true
	}
	if p.Timestamp != a.timestamp {
		a.invalid = false
	}
	if lost {
		a.invalid = true
	}
	if lost || p.Timestamp != a.timestamp {
		a.data = nil
		a.dep = codecs.H264Packet{}
	}
	a.have = true
	a.next = p.SequenceNumber + 1
	a.timestamp = p.Timestamp
	v, e := a.dep.Unmarshal(p.Payload)
	if e != nil || len(a.data)+len(v) > maxAU {
		a.data = nil
		a.invalid = true
		return nil, true, errors.New("invalid H264 partition")
	}
	a.data = append(a.data, v...)
	if !p.Marker {
		return nil, lost, nil
	}
	data := a.data
	a.data = nil
	if a.invalid {
		return nil, true, nil
	}
	return data, lost, nil
}

func isIDR(data []byte) bool {
	for i := 0; i+3 < len(data); i++ {
		if data[i] == 0 && data[i+1] == 0 && data[i+2] == 1 && data[i+3]&31 == 5 {
			return true
		}
	}
	return false
}

// writeAU writes MBR1: little-endian magic[4], payload bytes u32, flags u32,
// frame ID u32, sender timestamp-us u64, arrival-ns u64, user bytes u32, reserved u32.
// Flags: 1 keyframe, 2 discontinuity, 4 timestamp present, 8 ID present. The 40-byte
// header precedes user data (at most 255 bytes) and H.264 payload (at most maxAU).
// The reader can send 'K' on this socket to request a keyframe.
func writeAU(w io.Writer, a accessUnit) error {
	var h [40]byte
	copy(h[:4], "MBR1")
	binary.LittleEndian.PutUint32(h[4:8], uint32(len(a.data)))
	binary.LittleEndian.PutUint32(h[8:12], a.flags)
	binary.LittleEndian.PutUint32(h[12:16], a.id)
	binary.LittleEndian.PutUint64(h[16:24], a.timestamp)
	binary.LittleEndian.PutUint64(h[24:32], a.arrival)
	binary.LittleEndian.PutUint32(h[32:36], uint32(len(a.user)))
	for _, b := range [][]byte{h[:], a.user, a.data} {
		for len(b) > 0 {
			n, e := w.Write(b)
			if e != nil {
				return e
			}
			if n == 0 {
				return io.ErrShortWrite
			}
			b = b[n:]
		}
	}
	return nil
}

type sink struct {
	queue   chan accessUnit
	waitKey bool
}
type packetAge map[uint16]time.Time

func (p packetAge) push(sequence uint16, now time.Time) {
	if _, exists := p[sequence]; !exists {
		p[sequence] = now
	}
}

func (p packetAge) remove(sequence uint16) { delete(p, sequence) }

func (p packetAge) clear() { clear(p) }

func (p packetAge) expired(now time.Time) bool {
	if len(p) >= 1024 {
		return true
	}
	for _, arrived := range p {
		if now.Sub(arrived) >= 100*time.Millisecond {
			return true
		}
	}
	return false
}

type bridge struct {
	mu        sync.Mutex
	sinks     map[string]*sink
	tracks    map[string]*webrtc.TrackRemote
	plis      map[string]func()
	publisher string
	allowed   map[string]bool
}

// deliver queues a complete AU, discarding predictive frames until recovery at an IDR.
func (b *bridge) deliver(name string, track *webrtc.TrackRemote, a accessUnit) {
	var requestPLI func()
	b.mu.Lock()
	defer func() {
		b.mu.Unlock()
		// Network writes must not hold the mutex shared by all track readers.
		if requestPLI != nil {
			requestPLI()
		}
	}()
	s := b.sinks[name]
	if s == nil || b.tracks[name] != track {
		return
	}
	if a.flags&2 != 0 {
		s.waitKey = true
	}
	if s.waitKey {
		if a.flags&1 == 0 {
			return
		}
		a.flags |= 2
		s.waitKey = false
	}
	select {
	case s.queue <- a:
	default:
		// Never resume a predictive stream after dropping an AU without an IDR.
	drain:
		for {
			select {
			case <-s.queue:
			default:
				break drain
			}
		}
		s.waitKey = true
		requestPLI = b.plis[name]
	}
}

func (b *bridge) serve(ctx context.Context, c net.Conn) {
	defer c.Close()
	c.SetReadDeadline(time.Now().Add(3 * time.Second))
	r := bufio.NewReaderSize(io.LimitReader(c, 1024), 1024)
	pub, e := r.ReadString('\n')
	if e != nil {
		return
	}
	name, e := r.ReadString('\n')
	if e != nil {
		return
	}
	name = strings.TrimSpace(name)
	if strings.TrimSpace(pub) != b.publisher {
		log.Warn("RTP selection rejected: publisher mismatch", "publisher", strings.TrimSpace(pub))
		return
	}
	if !b.allowed[name] {
		log.Warn("RTP selection rejected: track not configured", "track", name)
		return
	}
	s := &sink{queue: make(chan accessUnit, 8), waitKey: true}
	b.mu.Lock()
	if b.sinks[name] != nil {
		b.mu.Unlock()
		log.Warn("RTP selection rejected: track already has a viewer", "track", name)
		return
	}
	b.sinks[name] = s
	pli := b.plis[name]
	b.mu.Unlock()
	defer func() { b.mu.Lock(); delete(b.sinks, name); b.mu.Unlock() }()
	if pli != nil {
		pli()
	}
	c.SetReadDeadline(time.Time{})
	disconnected := make(chan struct{})
	go func() {
		defer close(disconnected)
		var x [1]byte
		var last time.Time
		for {
			if _, err := io.ReadFull(c, x[:]); err != nil {
				return
			}
			if x[0] != 'K' {
				return
			}
			if time.Since(last) > 250*time.Millisecond {
				b.mu.Lock()
				pli := b.plis[name]
				b.mu.Unlock()
				if pli != nil {
					pli()
				}
				last = time.Now()
			}
		}
	}()
	for {
		select {
		case <-ctx.Done():
			return
		case <-disconnected:
			return
		case a := <-s.queue:
			c.SetWriteDeadline(time.Now().Add(time.Second))
			if writeAU(c, a) != nil {
				return
			}
		}
	}
}

func (b *bridge) subscribeTrack(track *webrtc.TrackRemote, pub *lksdk.RemoteTrackPublication, rp *lksdk.RemoteParticipant) {
	name := pub.Name()
	if rp.Identity() != b.publisher || !b.allowed[name] {
		pub.SetSubscribed(false)
		return
	}
	if !strings.EqualFold(track.Codec().MimeType, "video/h264") {
		log.Error("Expected H264", "track", name)
		return
	}
	pli := func() { rp.WritePLI(track.SSRC()) }
	old := b.registerTrack(name, track, pli)
	if old != nil {
		old.SetReadDeadline(time.Now())
	}
	go b.readTrack(name, track, pli)
}

// Registration belongs to subscription callback order, not worker scheduling order.
func (b *bridge) registerTrack(name string, track *webrtc.TrackRemote, pli func()) *webrtc.TrackRemote {
	b.mu.Lock()
	old := b.tracks[name]
	b.tracks[name] = track
	b.plis[name] = pli
	if s := b.sinks[name]; s != nil {
		s.waitKey = true
	drainOld:
		for {
			select {
			case <-s.queue:
			default:
				break drainOld
			}
		}
	}
	b.mu.Unlock()
	return old
}

func (b *bridge) readTrack(name string, track *webrtc.TrackRemote, pli func()) {
	defer func() {
		b.mu.Lock()
		if b.tracks[name] == track {
			delete(b.tracks, name)
			delete(b.plis, name)
		}
		b.mu.Unlock()
	}()
	pli()
	discontinuity := true
	waiting := true
	var lastPLI time.Time
	request := func() {
		if time.Since(lastPLI) > 250*time.Millisecond {
			pli()
			lastPLI = time.Now()
		}
	}
	var dropped bool
	sb := samplebuilder.New(1024, &codecs.H264Packet{}, 90000, samplebuilder.WithPacketDroppedHandler(func() { dropped = true; discontinuity = true; waiting = true; request() }))
	count := 0
	report := time.Now()
	pending := packetAge{}
	var assembly assembler
	for {
		b.mu.Lock()
		current := b.tracks[name] == track
		b.mu.Unlock()
		if !current {
			return
		}
		track.SetReadDeadline(time.Now().Add(100 * time.Millisecond))
		pkt, _, err := track.ReadRTP()
		if err != nil {
			if errors.Is(err, os.ErrDeadlineExceeded) {
				b.mu.Lock()
				current := b.tracks[name] == track
				b.mu.Unlock()
				if !current {
					return
				}
				// Silence between complete frames is valid, including low frame rates.
				if pending.expired(time.Now()) {
					sb.ForcePopPackets()
					pending.clear()
					discontinuity = true
					waiting = true
					request()
				}
				continue
			}
			return
		}
		pending.push(pkt.SequenceNumber, time.Now())
		sb.Push(pkt)
		packets := sb.PopPackets()
		if len(packets) == 0 && pending.expired(time.Now()) {
			packets = sb.ForcePopPackets()
			pending.clear()
			discontinuity = true
			waiting = true
			request()
		}
		if len(packets) == 0 {
			continue
		}
		for len(packets) > 0 {
			if dropped {
				// A forced pop may start at the last slice of a damaged IDR.
				// Conservatively discard that timestamp, including later slices.
				assembly.timestamp = packets[0].Timestamp
				assembly.invalid = true
				assembly.data = nil
				assembly.dep = codecs.H264Packet{}
				dropped = false
			}
			var data []byte
			bad := false
			for _, p := range packets {
				pending.remove(p.SequenceNumber)
				d, lost, e := assembly.push(p)
				if lost {
					discontinuity = true
					waiting = true
					request()
				}
				if e != nil {
					bad = true
				}
				if d != nil {
					data = d
				}
			}
			packets = sb.PopPackets()
			if bad {
				discontinuity = true
				waiting = true
				request()
				continue
			}
			if data == nil {
				continue
			}
			a, e := stripTrailer(data)
			if e != nil {
				log.Warn("Discard malformed AU", "track", name, "error", e)
				discontinuity = true
				waiting = true
				request()
				continue
			}
			if isIDR(a.data) {
				a.flags |= 1
				waiting = false
			}
			if waiting {
				request()
				continue
			}
			if discontinuity {
				a.flags |= 2
				discontinuity = false
			}
			a.arrival = 0
			b.deliver(name, track, a)
			count++
			if time.Since(report) > 5*time.Second {
				log.Info("RTP access units", "track", name, "fps", float64(count)/time.Since(report).Seconds(), "metadata", a.flags&12 == 12)
				count = 0
				report = time.Now()
			}
		}
	}
}

func validateURL(value string) error {
	u, err := neturl.Parse(value)
	if err != nil || u.Scheme != "wss" || u.Hostname() == "" || u.User != nil || u.Fragment != "" {
		return errors.New("LiveKit signaling requires a wss:// URL with a host and no userinfo or fragment")
	}
	return nil
}

func run() error {
	logger.InitFromConfig(&logger.Config{Level: "info"}, "isaaccapture.transport.livekit.rtp.sdk")
	lksdk.SetLogger(logger.GetLogger())
	log = slog.Default().With("logger", "isaaccapture.transport.livekit.rtp")
	url := flag.String("url", "", "LiveKit URL")
	tokenFile := flag.String("token-file", "", "Token file")
	socket := flag.String("socket", "", "New private Unix socket path")
	publisher := flag.String("publisher", "client-camera", "Publisher identity")
	tracks := flag.String("tracks", "head/left,head/right", "Comma-separated track names")
	flag.Parse()
	if *url == "" || *tokenFile == "" || *socket == "" {
		return errors.New("--url, --token-file and --socket are required")
	}
	if err := validateURL(*url); err != nil {
		return err
	}
	token, e := os.ReadFile(*tokenFile)
	if e != nil {
		return e
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	syscall.Umask(0077)
	listener, e := net.Listen("unix", *socket)
	if e != nil {
		return e
	}
	defer listener.Close()
	b := &bridge{sinks: map[string]*sink{}, tracks: map[string]*webrtc.TrackRemote{}, plis: map[string]func(){}, publisher: *publisher, allowed: map[string]bool{}}
	for _, t := range strings.Split(*tracks, ",") {
		b.allowed[t] = true
	}
	cb := lksdk.NewRoomCallback()
	subscribe := func(p *lksdk.RemoteTrackPublication, r *lksdk.RemoteParticipant) {
		if r.Identity() == b.publisher && b.allowed[p.Name()] {
			if err := p.SetSubscribed(true); err != nil {
				log.Error("Cannot subscribe", "track", p.Name(), "error", err)
			}
		}
	}
	cb.OnTrackPublished = subscribe
	cb.OnTrackSubscribed = func(t *webrtc.TrackRemote, p *lksdk.RemoteTrackPublication, r *lksdk.RemoteParticipant) {
		b.subscribeTrack(t, p, r)
	}
	cb.OnDisconnected = func() { stop() }
	room, e := lksdk.ConnectToRoomWithToken(*url, strings.TrimSpace(string(token)), cb, lksdk.WithAutoSubscribe(false), lksdk.WithCapabilities(livekit.ClientInfo_CAP_PACKET_TRAILER))
	if e != nil {
		return e
	}
	defer room.Disconnect()
	for _, participant := range room.GetRemoteParticipants() {
		for _, publication := range participant.TrackPublications() {
			if remote, ok := publication.(*lksdk.RemoteTrackPublication); ok {
				subscribe(remote, participant)
			}
		}
	}
	go func() { <-ctx.Done(); listener.Close() }()
	log.Info("RTP adapter ready", "socket", *socket, "publisher", *publisher)
	for {
		c, e := listener.Accept()
		if e != nil {
			if ctx.Err() != nil {
				return nil
			}
			return e
		}
		go b.serve(ctx, c)
	}
}

func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, "Media bridge RTP:", e)
		os.Exit(1)
	}
}
