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
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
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

// Helpers are also invoked directly by tests, before main configures logging.
var log = slog.Default().With("logger", "isaaccapture.transport.livekit.rtp")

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
	startup    bool
	dep        codecs.H264Packet
	data       []byte
	timestamp  uint32
	next       uint16
	have       bool
	invalid    bool
	wireBytes  int
	fragmented bool
	nalHeader  byte
}

// The bridge puts parameter sets before the slices of each IDR. A later
// slice can start a packet too, so only an SPS can establish the first AU.
func startsWithSPS(payload []byte) bool {
	if len(payload) < 2 || payload[0]&0x80 != 0 {
		return false
	}
	switch payload[0] & 31 {
	case 7: // Single NAL
		return true
	case 24: // STAP-A
		if len(payload) < 5 {
			return false
		}
		n := int(binary.BigEndian.Uint16(payload[1:3]))
		return n >= 2 && n <= len(payload)-3 && payload[3]&0x9f == 7
	case 28: // FU-A start
		return len(payload) >= 3 && payload[1] == 0x87
	}
	return false
}

func (a *assembler) push(p *rtp.Packet) ([]byte, bool, error) {
	// Padding consumes sequence numbers but carries no video or AU boundary.
	if len(p.Payload) == 0 {
		if a.have && p.SequenceNumber == a.next {
			a.next++
		}
		return nil, false, nil
	}
	// Only the first non-padding packet of a fresh subscription gets this
	// shortcut. After any loss or reset require a confirmed marker boundary.
	if a.startup {
		a.startup = false
		if startsWithSPS(p.Payload) {
			a.have, a.next = true, p.SequenceNumber
		}
	}
	if !a.have {
		if p.Marker {
			a.have, a.next, a.timestamp = true, p.SequenceNumber+1, p.Timestamp
			a.invalid = true
		}
		return nil, true, nil
	}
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
		a.wireBytes = 0
		a.fragmented = false
	}
	a.have = true
	a.next = p.SequenceNumber + 1
	a.timestamp = p.Timestamp
	reject := func() ([]byte, bool, error) {
		a.data = nil
		a.dep = codecs.H264Packet{}
		a.fragmented = false
		a.invalid = true
		return nil, true, errors.New("invalid or oversized H264 partition")
	}
	if a.invalid {
		return nil, true, nil
	}
	// Pion retains FU-A bytes internally until the end fragment. Budget before Unmarshal.
	if len(p.Payload) > maxAU-a.wireBytes-4 {
		return reject()
	}
	a.wireBytes += len(p.Payload) + 4
	kind := p.Payload[0] & 31
	if kind == 28 {
		if len(p.Payload) < 3 {
			return reject()
		}
		start, end := p.Payload[1]&128 != 0, p.Payload[1]&64 != 0
		header := (p.Payload[0] & 0xe0) | (p.Payload[1] & 31)
		if p.Payload[1]&32 != 0 || header&31 == 0 || header&31 > 23 || start && end {
			return reject()
		}
		if start {
			if a.fragmented {
				return reject()
			}
			a.fragmented, a.nalHeader = true, header
		} else if !a.fragmented || header != a.nalHeader {
			return reject()
		}
		if end {
			a.fragmented = false
		}
	} else if a.fragmented {
		return reject()
	}
	if p.Marker && a.fragmented {
		return reject()
	}
	v, e := a.dep.Unmarshal(p.Payload)
	if e != nil || len(a.data)+len(v) > maxAU {
		return reject()
	}
	a.data = append(a.data, v...)
	if !p.Marker {
		return nil, lost, nil
	}
	data := a.data
	a.data = nil
	a.wireBytes = 0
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
	track   *webrtc.TrackRemote
	queue   chan accessUnit
	waitKey bool
	close   func()
}
type packetQueue struct {
	builder              *samplebuilder.SampleBuilder
	pending              map[uint16]time.Time
	last, newest         uint16
	newestTimestamp      uint32
	haveLast, haveNewest bool
	damaged              uint32
	haveDamaged          bool
}

func newPacketQueue(onDrop func()) *packetQueue {
	q := &packetQueue{pending: map[uint16]time.Time{}}
	q.builder = samplebuilder.New(1024, &codecs.H264Packet{}, 90000,
		samplebuilder.WithPacketDroppedHandler(onDrop),
		samplebuilder.WithPacketReleaseHandler(func(p *rtp.Packet) {
			q.damaged, q.haveDamaged = p.Timestamp, true
			q.remove(p)
		}))
	return q
}
func (q *packetQueue) remove(p *rtp.Packet) {
	delete(q.pending, p.SequenceNumber)
	if !q.haveLast || int16(p.SequenceNumber-q.last) > 0 {
		q.last, q.haveLast = p.SequenceNumber, true
	}
}
func (q *packetQueue) push(p *rtp.Packet, now time.Time) {
	seq := p.SequenceNumber
	if q.haveLast && int16(seq-q.last) <= 0 {
		return
	}
	if _, exists := q.pending[seq]; exists {
		return
	}
	if q.haveNewest && int16(seq-q.newest) <= -1024 {
		return
	}
	if !q.haveNewest || int16(seq-q.newest) > 0 {
		q.newest, q.haveNewest = seq, true
		q.newestTimestamp = p.Timestamp
	}
	q.pending[seq] = now
	q.builder.Push(p)
}
func (q *packetQueue) expired(now time.Time) bool {
	for _, at := range q.pending {
		if now.Sub(at) >= 100*time.Millisecond {
			return true
		}
	}
	return false
}
func (q *packetQueue) pop(force bool) []*rtp.Packet {
	var packets []*rtp.Packet
	if force {
		packets = q.builder.ForcePopPackets()
	} else {
		packets = q.builder.PopPackets()
	}
	for _, p := range packets {
		q.remove(p)
	}
	return packets
}

// Released fragments identify the damaged timestamp, not the intact AU returned after it.
func (q *packetQueue) prepare(a *assembler, timestamp uint32) {
	if q.haveDamaged {
		*a = assembler{timestamp: timestamp, invalid: q.damaged == timestamp}
		q.haveDamaged = false
	}
}

// Coalesce requests during the interval, retaining one trailing recovery request.
type keyframeRequests struct {
	pending atomic.Bool
	changed chan struct{}
	stop    chan struct{}
	done    chan struct{}
}

func newKeyframeRequests(send func(), interval time.Duration) *keyframeRequests {
	r := &keyframeRequests{changed: make(chan struct{}, 1), stop: make(chan struct{}), done: make(chan struct{})}
	go func() {
		defer close(r.done)
		timer := time.NewTimer(time.Hour)
		timer.Stop()
		defer timer.Stop()
		var due <-chan time.Time
		var last time.Time
		for {
			select {
			case <-r.stop:
				return
			case <-r.changed:
				if !r.pending.Load() {
					timer.Stop()
					due = nil
					continue
				}
				if due != nil {
					continue
				}
				if remaining := interval - time.Since(last); remaining > 0 {
					timer.Reset(remaining)
					due = timer.C
					continue
				}
			case <-due:
				due = nil
			}
			// An IDR can arrive while both the timer and a queued wake-up are ready.
			if r.pending.Swap(false) {
				send()
				last = time.Now()
			}
		}
	}()
	return r
}

func (r *keyframeRequests) setPending(wanted bool) {
	if r.pending.Swap(wanted) == wanted {
		return
	}
	select {
	case r.changed <- struct{}{}:
	default:
	}
}

func (r *keyframeRequests) request() { r.setPending(true) }
func (r *keyframeRequests) cancel()  { r.setPending(false) }

func (r *keyframeRequests) close() {
	close(r.stop)
	<-r.done
}

type bridge struct {
	managed        bool
	subscriptionMu sync.Mutex
	publications   map[string]*lksdk.RemoteTrackPublication
	mu             sync.Mutex
	sinks          map[string]*sink
	tracks         map[string]*webrtc.TrackRemote
	plis           map[string]func()
	publisher      string
	allowed        map[string]bool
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
	// A late predictive frame from a retiring subscription must not bind a
	// replacement reader. A late IDR is indistinguishable until the track changes.
	s.track = track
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
	name = strings.TrimSuffix(name, "\n")
	pub = strings.TrimSuffix(pub, "\n")
	if !b.managed && pub != b.publisher {
		log.Warn("RTP selection rejected: publisher mismatch", "publisher", pub)
		return
	}
	if !b.managed && !b.allowed[name] {
		log.Warn("RTP selection rejected: track not configured", "track", name)
		return
	}
	if pub == "" || name == "" || len(pub) > 256 || len(name) > 256 || strings.ContainsAny(pub+name, "\r\x00") {
		return
	}
	name = b.selection(pub, name)
	s := &sink{queue: make(chan accessUnit, 8), waitKey: true, close: func() { c.Close() }}
	b.mu.Lock()
	if b.sinks[name] != nil {
		b.mu.Unlock()
		log.Warn("RTP selection rejected: track already has a viewer", "track", name)
		return
	}
	b.sinks[name] = s
	pli := b.plis[name]
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		if b.sinks[name] == s {
			delete(b.sinks, name)
		}
		b.mu.Unlock()
		b.refresh(name)
	}()
	b.refresh(name)
	if pli != nil {
		pli()
	}
	c.SetReadDeadline(time.Time{})
	requests := newKeyframeRequests(func() { b.requestKeyframe(name, s) }, 250*time.Millisecond)
	defer requests.close()
	disconnected := make(chan struct{})
	go func() {
		defer close(disconnected)
		var x [1]byte
		for {
			if _, err := io.ReadFull(c, x[:]); err != nil {
				return
			}
			if x[0] != 'K' {
				return
			}
			requests.request()
		}
	}()
	for {
		select {
		case <-ctx.Done():
			return
		case <-disconnected:
			return
		case a := <-s.queue:
			if a.flags&1 != 0 {
				requests.cancel()
			}
			c.SetWriteDeadline(time.Now().Add(time.Second))
			if writeAU(c, a) != nil {
				return
			}
		}
	}
}

func (b *bridge) subscribeTrack(track *webrtc.TrackRemote, pub *lksdk.RemoteTrackPublication, rp *lksdk.RemoteParticipant) {
	name := b.selection(rp.Identity(), pub.Name())
	if !b.wanted(rp.Identity(), pub.Name()) {
		if b.managed {
			b.refresh(name)
		} else {
			pub.SetSubscribed(false)
		}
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
	if old != nil && old != track {
		b.closeSink(name, old)
	}
	b.mu.Unlock()
	return old
}

// Caller holds mu. The receiver owns camera grouping and reconnects paired streams.
func (b *bridge) closeSink(name string, owner *webrtc.TrackRemote) {
	if s := b.sinks[name]; s != nil && s.track == owner {
		if s.close != nil {
			s.close()
		}
		delete(b.sinks, name)
	}
}

func (b *bridge) requestKeyframe(name string, source *sink) {
	b.mu.Lock()
	var pli func()
	if b.sinks[name] == source {
		pli = b.plis[name]
	}
	b.mu.Unlock()
	// Capture the callback under the ownership check; never resolve a successor
	// track after releasing the lock, and never hold mu across network writes.
	if pli != nil {
		pli()
	}
}

func (b *bridge) retireTrack(name string, track *webrtc.TrackRemote) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.tracks[name] == track {
		delete(b.tracks, name)
		delete(b.plis, name)
		b.closeSink(name, track)
	}
}

func (b *bridge) readTrack(name string, track *webrtc.TrackRemote, pli func()) {
	b.readPackets(name, track, func() (*rtp.Packet, error) {
		track.SetReadDeadline(time.Now().Add(100 * time.Millisecond))
		pkt, _, err := track.ReadRTP()
		return pkt, err
	}, pli)
}

// Keep ownership, reordering, recovery and delivery in the same loop for live and test readers.
func (b *bridge) readPackets(name string, track *webrtc.TrackRemote, read func() (*rtp.Packet, error), pli func()) {
	defer b.retireTrack(name, track)
	requests := newKeyframeRequests(pli, 250*time.Millisecond)
	defer requests.close()
	request := requests.request
	request()
	discontinuity := true
	waiting := true
	q := newPacketQueue(func() { discontinuity = true; waiting = true; request() })
	count := 0
	report := time.Now()
	assembly := assembler{startup: true}
	for {
		b.mu.Lock()
		current := b.tracks[name] == track
		b.mu.Unlock()
		if !current {
			return
		}
		pkt, err := read()
		if err != nil && !errors.Is(err, os.ErrDeadlineExceeded) {
			return
		}
		if err == nil {
			q.push(pkt, time.Now())
		}
		packets := q.pop(false)
		if len(packets) == 0 && q.expired(time.Now()) {
			packets = q.pop(true)
			discontinuity, waiting = true, true
			request()
			if len(packets) == 0 {
				// A lone unfinished fragment cannot be force-popped. Drop the bounded partial queue.
				assembly = assembler{timestamp: q.newestTimestamp, invalid: true}
				last := q.newest
				q = newPacketQueue(func() { discontinuity = true; waiting = true; request() })
				q.last, q.haveLast = last, true
			}
		}
		for len(packets) > 0 {
			q.prepare(&assembly, packets[0].Timestamp)
			var data []byte
			bad := false
			for _, p := range packets {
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
			packets = q.pop(false)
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
				requests.cancel()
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

func validateSocket(path string) error {
	if !filepath.IsAbs(path) || strings.ContainsRune(path, 0) {
		return errors.New("--socket requires an absolute filesystem path, not an abstract address")
	}
	return nil
}

func run() error {
	logger.InitFromConfig(&logger.Config{Level: "info"}, "isaaccapture.transport.livekit.rtp.sdk")
	lksdk.SetLogger(logger.GetLogger())
	log = slog.Default().With("logger", "isaaccapture.transport.livekit.rtp")
	url := flag.String("url", "", "LiveKit URL")
	controlFD := flag.Int("control-fd", -1, "Parent control socket (managed mode)")
	tokenFile := flag.String("token-file", "", "Token file")
	socket := flag.String("socket", "", "New private Unix socket path")
	publisher := flag.String("publisher", "client-camera", "Publisher identity")
	tracks := flag.String("tracks", "head/left,head/right", "Comma-separated track names")
	flag.Parse()
	if *url == "" || (*tokenFile == "" && *controlFD < 0) || *socket == "" {
		return errors.New("--url, --token-file and --socket are required")
	}
	if err := validateURL(*url); err != nil {
		return err
	}
	if err := validateSocket(*socket); err != nil {
		return err
	}
	var token []byte
	var control net.Conn
	var e error
	if *controlFD >= 0 {
		if *tokenFile != "" {
			return errors.New("choose token-file or managed control, not both")
		}
		control, token, e = managedControl(*controlFD)
	} else {
		token, e = os.ReadFile(*tokenFile)
	}
	if e != nil {
		return e
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if control != nil {
		done := make(chan struct{})
		defer func() { close(done); control.Close() }()
		go watchParent(control, done, stop, func() {
			os.Remove(*socket)
			os.Remove(filepath.Dir(*socket))
			os.Exit(0)
		})
	}
	syscall.Umask(0077)
	listener, e := net.Listen("unix", *socket)
	if e != nil {
		return e
	}
	defer listener.Close()
	b := &bridge{managed: control != nil, publications: map[string]*lksdk.RemoteTrackPublication{}, sinks: map[string]*sink{}, tracks: map[string]*webrtc.TrackRemote{}, plis: map[string]func(){}, publisher: *publisher, allowed: map[string]bool{}}
	for _, t := range strings.Split(*tracks, ",") {
		b.allowed[t] = true
	}
	cb := lksdk.NewRoomCallback()
	cb.OnTrackPublished = b.observe
	cb.OnTrackUnpublished = b.forget
	cb.OnTrackSubscribed = func(t *webrtc.TrackRemote, p *lksdk.RemoteTrackPublication, r *lksdk.RemoteParticipant) {
		b.subscribeTrack(t, p, r)
	}
	cb.OnTrackUnsubscribed = func(t *webrtc.TrackRemote, p *lksdk.RemoteTrackPublication, r *lksdk.RemoteParticipant) {
		b.retireTrack(b.selection(r.Identity(), p.Name()), t)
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
				b.observe(remote, participant)
			}
		}
	}
	go func() { <-ctx.Done(); listener.Close() }()
	if control != nil {
		control.SetWriteDeadline(time.Now().Add(time.Second))
		if _, e := control.Write([]byte{'R'}); e != nil {
			return e
		}
		control.SetWriteDeadline(time.Time{})
	}
	log.Info("RTP adapter ready", "socket", *socket, "managed", b.managed)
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
