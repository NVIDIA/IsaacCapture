// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"github.com/livekit/server-sdk-go/v2/pkg/samplebuilder"
	"github.com/pion/rtp"
	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"
	"io"
	"net"
	"testing"
	"testing/synctest"
	"time"
)

func TestTrailer(t *testing.T) {
	data := []byte{0, 0, 0, 1, 0x65, 9}
	raw := []byte{1, 8, 0, 0, 0, 0, 0, 0, 1, 2, 2, 4, 0, 0, 0, 7, 3, 3, 1, 2, 3}
	for i := range raw {
		raw[i] ^= 255
	}
	raw = append(raw, byte(len(raw)+5)^255)
	raw = append(raw, []byte("LKTS")...)
	a, e := stripTrailer(append(append([]byte(nil), data...), raw...))
	if e != nil || a.timestamp != 258 || a.id != 7 || a.flags != 12 || !bytes.Equal(a.data, data) || !bytes.Equal(a.user, []byte{1, 2, 3}) {
		t.Fatalf("trailer: %+v %v", a, e)
	}
	raw[0] = 1 ^ 255
	raw[1] = 200 ^ 255
	if _, e = stripTrailer(append(data, raw...)); e == nil {
		t.Fatal("accepted malformed TLV")
	}
}
func TestReorderedFragmentedIDRAndWrap(t *testing.T) {
	sb := samplebuilder.New(64, &codecs.H264Packet{}, 90000)
	packets := []*rtp.Packet{
		{Header: rtp.Header{SequenceNumber: 65534, Timestamp: 123}, Payload: []byte{0x7c, 0x85, 1, 2}},
		{Header: rtp.Header{SequenceNumber: 65535, Timestamp: 123}, Payload: []byte{0x7c, 0x05, 3, 4}},
		{Header: rtp.Header{SequenceNumber: 0, Timestamp: 123, Marker: true}, Payload: []byte{0x7c, 0x45, 5, 6}},
	}
	sb.Push(packets[0])
	sb.Push(packets[2])
	if len(sb.PopPackets()) != 0 {
		t.Fatal("released incomplete frame")
	}
	sb.Push(packets[1])
	out := sb.PopPackets()
	d := &codecs.H264Packet{}
	var data []byte
	for _, p := range out {
		v, e := d.Unmarshal(p.Payload)
		if e != nil {
			t.Fatal(e)
		}
		data = append(data, v...)
	}
	if !bytes.Equal(data, []byte{0, 0, 0, 1, 0x65, 1, 2, 3, 4, 5, 6}) || !isIDR(data) {
		t.Fatalf("bad assembled IDR %x", data)
	}
}
func TestQueueOverflowRequiresKeyframe(t *testing.T) {
	s := &sink{queue: make(chan accessUnit, 1)}
	b := &bridge{sinks: map[string]*sink{"left": s}, plis: map[string]func(){}}
	b.deliver("left", nil, accessUnit{data: []byte{1}})
	b.deliver("left", nil, accessUnit{data: []byte{2}})
	b.deliver("left", nil, accessUnit{data: []byte{3}})
	if len(s.queue) != 0 {
		t.Fatal("kept predictive frame after loss")
	}
	b.deliver("left", nil, accessUnit{data: []byte{4}, flags: 1})
	if a := <-s.queue; a.flags != 3 {
		t.Fatal("missing decoder reset")
	}
}
func TestWireHeader(t *testing.T) {
	var b bytes.Buffer
	a := accessUnit{data: []byte{1, 2}, user: []byte{3}, flags: 15, id: 12, timestamp: 456, arrival: 789}
	if e := writeAU(&b, a); e != nil {
		t.Fatal(e)
	}
	v := b.Bytes()
	if len(v) != 43 || string(v[:4]) != "MBR1" || binary.LittleEndian.Uint64(v[16:24]) != 456 || !bytes.Equal(v[40:], []byte{3, 1, 2}) {
		t.Fatal("wire framing mismatch")
	}
}

func TestAccessUnitIncludesParameterSets(t *testing.T) {
	a := assembler{have: true, next: 0, timestamp: 0xffffffff}
	// Separate single-NAL packets are one frame until the marker, not three frames.
	for i, payload := range [][]byte{{0x67, 1}, {0x68, 2}, {0x65, 3}} {
		p := &rtp.Packet{Header: rtp.Header{SequenceNumber: uint16(i), Timestamp: 5, Marker: i == 2}, Payload: payload}
		data, lost, e := a.push(p)
		if e != nil || lost {
			t.Fatalf("assembly: %v %v", lost, e)
		}
		if i < 2 && data != nil {
			t.Fatal("premature access unit")
		}
		if i == 2 && !bytes.Equal(data, []byte{0, 0, 0, 1, 0x67, 1, 0, 0, 0, 1, 0x68, 2, 0, 0, 0, 1, 0x65, 3}) {
			t.Fatalf("lost parameter sets: %x", data)
		}
	}
}
func TestMissingPacketMarksDiscontinuity(t *testing.T) {
	a := assembler{have: true, next: 2, timestamp: 0xffffffff}
	a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 2, Timestamp: 5}, Payload: []byte{0x67, 1}})
	_, lost, _ := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 4, Timestamp: 5, Marker: true}, Payload: []byte{0x61, 3}})
	if !lost {
		t.Fatal("packet gap did not invalidate predictive references")
	}
}
func FuzzTrailer(f *testing.F) {
	f.Add([]byte{0, 0, 0, 1, 0x65, 1})
	f.Add([]byte{0xff, 'L', 'K', 'T', 'S'})
	f.Fuzz(func(t *testing.T, b []byte) {
		a, e := stripTrailer(b)
		if e == nil && len(a.data) > len(b) {
			t.Fatal("invalid length")
		}
	})
}

func TestSampleBuilderLossRecovery(t *testing.T) {
	drops := 0
	sb := samplebuilder.New(64, &codecs.H264Packet{}, 90000, samplebuilder.WithPacketDroppedHandler(func() { drops++ }))
	sb.Push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 1, Timestamp: 10}, Payload: []byte{0x7c, 0x81, 1}})
	sb.Push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 3, Timestamp: 10, Marker: true}, Payload: []byte{0x7c, 0x41, 3}})
	sb.Push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 4, Timestamp: 20, Marker: true}, Payload: []byte{0x65, 4}})
	if len(sb.PopPackets()) != 0 {
		t.Fatal("released incomplete access unit")
	}
	out := sb.ForcePopPackets()
	if drops == 0 || len(out) != 1 || out[0].Timestamp != 20 {
		t.Fatalf("failed recovery: drops=%d packets=%v", drops, out)
	}
}

func TestSignalingURL(t *testing.T) {
	for _, url := range []string{"ws://host", "http://host", "wss://", "wss://user:pass@host", "wss://host/#fragment"} {
		if validateURL(url) == nil {
			t.Fatalf("accepted %q", url)
		}
	}
	if err := validateURL("wss://host:8443/"); err != nil {
		t.Fatal(err)
	}
}

func TestDamagedMultiSliceIDR(t *testing.T) {
	a := assembler{have: true, next: 1, timestamp: 0xffffffff}
	a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 1, Timestamp: 5}, Payload: []byte{0x65, 1}})
	data, lost, _ := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 3, Timestamp: 5}, Payload: []byte{0x65, 3}})
	if data != nil || !lost {
		t.Fatal("accepted gap")
	}
	data, _, _ = a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 4, Timestamp: 5, Marker: true}, Payload: []byte{0x65, 4}})
	if data != nil {
		t.Fatal("accepted final slice of damaged IDR")
	}
	data, _, err := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 5, Timestamp: 6, Marker: true}, Payload: []byte{0x65, 5}})
	if err != nil || !isIDR(data) {
		t.Fatal("did not recover at intact IDR")
	}
}

func TestRetiredTrackCannotEnqueue(t *testing.T) {
	old, current := &webrtc.TrackRemote{}, &webrtc.TrackRemote{}
	s := &sink{queue: make(chan accessUnit, 2)}
	b := &bridge{sinks: map[string]*sink{"eye": s}, tracks: map[string]*webrtc.TrackRemote{"eye": current}}
	b.deliver("eye", old, accessUnit{flags: 1})
	if len(s.queue) != 0 {
		t.Fatal("retired reader enqueued a frame")
	}
	b.deliver("eye", current, accessUnit{flags: 1})
	if len(s.queue) != 1 {
		t.Fatal("current reader rejected")
	}
}

// A PLI callback may need bridge state; it must never run under the delivery mutex.
func TestOverflowPLIOutsideLock(t *testing.T) {
	s := &sink{queue: make(chan accessUnit, 1)}
	b := &bridge{sinks: map[string]*sink{"left": s}, plis: map[string]func(){}}
	called := false
	b.plis["left"] = func() {
		if !b.mu.TryLock() {
			t.Fatal("PLI called while bridge mutex held")
		}
		b.mu.Unlock()
		called = true
	}
	b.deliver("left", nil, accessUnit{data: []byte{1}})
	b.deliver("left", nil, accessUnit{data: []byte{2}})
	if !called {
		t.Fatal("missing recovery request")
	}
}

func TestLowFrameRateDoesNotExpireBetweenFrames(t *testing.T) {
	q := newPacketQueue(func() { t.Fatal("unexpected drop") })
	start := time.Now()
	for frame := 0; frame < 5; frame++ {
		now := start.Add(time.Duration(frame) * 200 * time.Millisecond)
		if q.expired(now) {
			t.Fatal("idle interval treated as loss")
		}
		for fragment := 0; fragment < 2; fragment++ {
			payload := []byte{0x7c, 0x81, 1}
			if fragment == 1 {
				payload = []byte{0x7c, 0x41, 2}
			}
			q.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: uint16(frame*2 + fragment), Timestamp: uint32(frame * 18000), Marker: fragment == 1}, Payload: payload}, now)
			q.pop(false)
			if q.expired(now) {
				t.Fatal("fresh fragment expired")
			}
		}
		if len(q.pending) != 0 {
			t.Fatal("completed frame retained timer")
		}
	}
}

func TestConsumedDuplicatesAndInternalDrops(t *testing.T) {
	q := newPacketQueue(func() {})
	now := time.Now()
	packet := func(seq uint16) *rtp.Packet {
		return &rtp.Packet{Header: rtp.Header{SequenceNumber: seq, Timestamp: uint32(seq), Marker: true}, Payload: []byte{0x65, 1}}
	}
	q.push(packet(10), now)
	q.pop(false)
	q.push(packet(10), now)
	if q.expired(now.Add(time.Second)) {
		t.Fatal("consumed duplicate retained timer")
	}
	q.push(packet(11), now)
	q.push(packet(5000), now.Add(time.Second)) // builder releases the old window
	q.pop(true)
	if len(q.pending) != 0 {
		t.Fatal("internally released packets retained timers")
	}
}

func TestForcedRecoveryReestablishesBoundary(t *testing.T) {
	q := newPacketQueue(func() {})
	now := time.Now()
	for _, p := range []*rtp.Packet{
		{Header: rtp.Header{SequenceNumber: 1, Timestamp: 10}, Payload: []byte{0x7c, 0x81, 1}},
		{Header: rtp.Header{SequenceNumber: 3, Timestamp: 10, Marker: true}, Payload: []byte{0x7c, 0x41, 3}},
		{Header: rtp.Header{SequenceNumber: 4, Timestamp: 20, Marker: true}, Payload: []byte{0x65, 4}},
		{Header: rtp.Header{SequenceNumber: 5, Timestamp: 30, Marker: true}, Payload: []byte{0x61, 5}},
	} {
		q.push(p, now)
	}
	if !q.expired(now.Add(time.Second)) {
		t.Fatal("missing timeout")
	}
	recovered := q.pop(true)
	if len(recovered) != 1 || recovered[0].Timestamp != 20 || q.damaged == 20 {
		t.Fatal("discarded intact recovery IDR")
	}
	a := assembler{have: true, next: 1, timestamp: 5}
	q.prepare(&a, recovered[0].Timestamp)
	if data, _, err := a.push(recovered[0]); err != nil || data != nil {
		t.Fatal("accepted an AU without a known start after reset")
	}
	if data, _, err := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 5, Timestamp: 30, Marker: true}, Payload: []byte{0x65, 5}}); err != nil || !isIDR(data) {
		t.Fatal("did not recover after the observed marker")
	}
	if next := q.pop(false); len(next) != 1 || next[0].Timestamp != 30 {
		t.Fatal("stranded next AU")
	}
	if len(q.pending) != 0 {
		t.Fatal("stale timer")
	}
}

func TestFragmentBudgetAndTransitions(t *testing.T) {
	for _, payload := range [][]byte{{0x7c, 0x05, 1}, {0x7c, 0xc5, 1}, {0x7c, 0x85}} {
		a := assembler{have: true, next: 0, timestamp: 0xffffffff}
		if _, _, err := a.push(&rtp.Packet{Payload: payload}); err == nil {
			t.Fatalf("accepted invalid FU-A %x", payload)
		}
	}
	a := assembler{have: true, next: 1, timestamp: 0xffffffff}
	large := make([]byte, maxAU-4)
	large[0], large[1] = 0x7c, 0x85
	if _, _, err := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 1, Timestamp: 1}, Payload: large}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 2, Timestamp: 1}, Payload: []byte{0x7c, 0x05, 1}}); err == nil {
		t.Fatal("unbounded FU-A accepted")
	}
	if data, _, _ := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 3, Timestamp: 1, Marker: true}, Payload: []byte{0x7c, 0x45, 2}}); data != nil {
		t.Fatal("emitted rejected access unit")
	}
	if data, _, err := a.push(&rtp.Packet{Header: rtp.Header{SequenceNumber: 4, Timestamp: 2, Marker: true}, Payload: []byte{0x65, 3}}); err != nil || !isIDR(data) {
		t.Fatal("failed recovery")
	}
}
func TestSocketPath(t *testing.T) {
	for _, s := range []string{"", "@abstract", "relative", "\x00hidden"} {
		if validateSocket(s) == nil {
			t.Fatalf("accepted %q", s)
		}
	}
	if err := validateSocket("/tmp/private/rtp.sock"); err != nil {
		t.Fatal(err)
	}
}
func TestReplacementAndRetirementCloseReaders(t *testing.T) {
	old, current := &webrtc.TrackRemote{}, &webrtc.TrackRemote{}
	closed := 0
	b := &bridge{tracks: map[string]*webrtc.TrackRemote{"left": old}, plis: map[string]func(){}, sinks: map[string]*sink{
		"left": {track: old, close: func() { closed++ }}, "right": {close: func() { closed++ }},
	}}
	b.registerTrack("left", current, func() {})
	if closed != 1 || len(b.sinks) != 1 {
		t.Fatal("replacement reused old sockets")
	}
	b.sinks["left"] = &sink{track: current, close: func() { closed++ }}
	b.retireTrack("left", old)
	if closed != 1 {
		t.Fatal("retired reader closed replacement")
	}
	b.retireTrack("left", current)
	if closed != 2 {
		t.Fatal("terminal loss left socket open")
	}
}

func TestRegistrationPrecedesWorkerScheduling(t *testing.T) {
	old, current := &webrtc.TrackRemote{}, &webrtc.TrackRemote{}
	b := &bridge{tracks: map[string]*webrtc.TrackRemote{}, plis: map[string]func(){}, sinks: map[string]*sink{}}
	b.registerTrack("left", old, func() {})
	if b.registerTrack("left", current, func() {}) != old {
		t.Fatal("wrong superseded track")
	}
	s := &sink{queue: make(chan accessUnit, 2)}
	b.sinks["left"] = s
	b.deliver("left", old, accessUnit{data: []byte{1}})
	b.deliver("left", current, accessUnit{data: []byte{2}})
	if len(s.queue) != 1 || (<-s.queue).data[0] != 2 {
		t.Fatal("stale worker replaced current subscription")
	}
}

func TestExactTrackSelection(t *testing.T) {
	for _, selection := range []string{"publisher\n head/left\n", "publisher \nhead/left\n", "publisher\nhead/left \n"} {
		b := &bridge{publisher: "publisher", allowed: map[string]bool{"head/left": true}, sinks: map[string]*sink{}}
		client, server := net.Pipe()
		done := make(chan struct{})
		go func() { b.serve(context.Background(), server); close(done) }()
		client.SetDeadline(time.Now().Add(time.Second))
		if _, err := io.WriteString(client, selection); err != nil {
			t.Fatal(err)
		}
		select {
		case <-done:
		case <-time.After(time.Second):
			t.Fatal("nonmatching selection was accepted")
		}
		client.Close()
	}
}

func TestRetiredSinkCannotRequestSuccessorKeyframe(t *testing.T) {
	old, current := &sink{}, &sink{}
	calls := 0
	b := &bridge{sinks: map[string]*sink{"left": current}, plis: map[string]func(){"left": func() { calls++ }}}
	b.requestKeyframe("left", old)
	if calls != 0 {
		t.Fatal("retired sink requested successor feedback")
	}
	b.requestKeyframe("left", current)
	if calls != 1 {
		t.Fatal("current sink lost feedback")
	}
}

func TestRetirementPreservesUnboundReplacementReader(t *testing.T) {
	old := &webrtc.TrackRemote{}
	closed := false
	replacement := &sink{queue: make(chan accessUnit, 1), waitKey: true, close: func() { closed = true }}
	b := &bridge{tracks: map[string]*webrtc.TrackRemote{"left": old}, plis: map[string]func(){}, sinks: map[string]*sink{"left": replacement}}
	b.deliver("left", old, accessUnit{data: []byte{0x41, 2}})
	if replacement.track != nil || len(replacement.queue) != 0 {
		t.Fatal("late inter frame bound the replacement reader")
	}
	b.retireTrack("left", old)
	if closed || b.sinks["left"] != replacement {
		t.Fatal("old track closed a reader that has not received its frames")
	}
	current := &webrtc.TrackRemote{}
	b.registerTrack("left", current, func() {})
	b.deliver("left", current, accessUnit{flags: 1, data: []byte{0x65, 1}})
	if len(replacement.queue) != 1 {
		t.Fatal("replacement did not receive successor video")
	}
	b.retireTrack("left", current)
	if !closed {
		t.Fatal("owner retirement did not close its reader")
	}
}

func TestPaddingPreservesFragmentAssembly(t *testing.T) {
	a := assembler{have: true, next: 1, timestamp: 0xffffffff}
	packets := []*rtp.Packet{
		{Header: rtp.Header{SequenceNumber: 1, Timestamp: 1}, Payload: []byte{0x7c, 0x85, 1}},
		{Header: rtp.Header{SequenceNumber: 2, Timestamp: 99, Padding: true}},
		{Header: rtp.Header{SequenceNumber: 3, Timestamp: 1, Marker: true}, Payload: []byte{0x7c, 0x45, 2}},
	}
	for i, p := range packets {
		data, lost, err := a.push(p)
		if lost || err != nil {
			t.Fatalf("padding caused loss at %d: %v", i, err)
		}
		if i == 2 && !isIDR(data) {
			t.Fatal("padding interrupted IDR")
		}
	}
}

func TestPaddingThroughPacketQueue(t *testing.T) {
	drops := 0
	var units [][]byte
	q := newPacketQueue(func() { drops++ })
	a := assembler{have: true, next: 1, timestamp: 0xffffffff}
	for _, p := range []*rtp.Packet{
		{Header: rtp.Header{SequenceNumber: 1, Timestamp: 1, Marker: true}, Payload: []byte{0x65, 1}},
		{Header: rtp.Header{SequenceNumber: 2, Timestamp: 1, Padding: true}},
		{Header: rtp.Header{SequenceNumber: 3, Timestamp: 2, Marker: true}, Payload: []byte{0x41, 2}},
	} {
		q.push(p, time.Now())
		for packets := q.pop(false); len(packets) > 0; packets = q.pop(false) {
			q.prepare(&a, packets[0].Timestamp)
			for _, packet := range packets {
				data, lost, err := a.push(packet)
				if lost || err != nil {
					t.Fatalf("padding marked corruption: %v", err)
				}
				if data != nil {
					units = append(units, data)
				}
			}
		}
	}
	if drops != 0 {
		t.Fatalf("padding requested %d keyframes", drops)
	}
	if len(units) != 2 || !bytes.Equal(units[1], []byte{0, 0, 0, 1, 0x41, 2}) {
		t.Fatalf("missing predictive frame after padding: %x", units)
	}
}

func TestKeyframeRecoveryCancelsPendingRetry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sends := 0
		r := newKeyframeRequests(func() { sends++ }, 250*time.Millisecond)
		defer r.close()
		r.request()
		synctest.Wait()
		r.request()
		synctest.Wait() // Trailing request is armed.
		time.Sleep(100 * time.Millisecond)
		r.cancel()
		time.Sleep(300 * time.Millisecond)
		synctest.Wait()
		if sends != 1 {
			t.Fatalf("sent %d requests for a resolved loss", sends)
		}
		r.request()
		synctest.Wait()
		if sends != 2 {
			t.Fatal("cancel suppressed the next independent loss")
		}
	})
}

func TestSubscriptionStartsAtSPS(t *testing.T) {
	for _, payloads := range [][][]byte{
		{{0x67, 1}, {0x68, 2}, {0x65, 3}},
		{{0x78, 0, 2, 0x67, 1, 0, 2, 0x68, 2}, {0x65, 3}},
		{{0x7c, 0x87, 1}, {0x7c, 0x47, 2}, {0x68, 2}, {0x65, 3}},
	} {
		a := assembler{startup: true}
		reset := assembler{}
		for i, payload := range payloads {
			p := &rtp.Packet{Header: rtp.Header{SequenceNumber: uint16(i + 10), Timestamp: 7, Marker: i == len(payloads)-1}, Payload: payload}
			data, lost, err := a.push(p)
			if err != nil || lost || isIDR(data) != p.Marker {
				t.Fatalf("first intact IDR lost at packet %d: %x %v", i, data, err)
			}
			if d, _, _ := reset.push(p); d != nil {
				t.Fatal("startup shortcut used after loss")
			}
		}
	}
}

func TestKeyframeRequestRetainsTrailingRetry(t *testing.T) {
	sent := make(chan time.Time, 4)
	requests := newKeyframeRequests(func() { sent <- time.Now() }, 30*time.Millisecond)
	defer requests.close()
	requests.request()
	var first time.Time
	select {
	case first = <-sent:
	case <-time.After(time.Second):
		t.Fatal("initial PLI missing")
	}
	requests.request()
	select {
	case second := <-sent:
		if second.Sub(first) < 25*time.Millisecond {
			t.Fatal("PLI rate limit bypassed")
		}
	case <-time.After(time.Second):
		t.Fatal("rate-limited PLI was discarded")
	}
}

func TestReaderRejectsUnknownAccessUnitStart(t *testing.T) {
	for _, reset := range []bool{false, true} {
		for _, payloads := range [][][]byte{
			{{0x68, 1}, {0x65, 2}},                 // SPS was lost before PPS and IDR.
			{{0x65, 2}},                            // First slice of a multi-slice IDR was lost.
			{{0x7c, 0x85, 2}, {0x7c, 0x45, 3}},     // A complete later FU-A slice.
			{{0x78, 0, 2, 0x68, 1, 0, 2, 0x65, 2}}, // Later NALs in STAP-A.
		} {
			t.Run(fmt.Sprintf("reset=%v/payload=%x", reset, payloads[0]), func(t *testing.T) {
				owner := &webrtc.TrackRemote{}
				s := &sink{track: owner, queue: make(chan accessUnit, 16), waitKey: true, close: func() {}}
				b := &bridge{tracks: map[string]*webrtc.TrackRemote{"head/left": owner},
					sinks: map[string]*sink{"head/left": s}, plis: map[string]func(){}}
				var packets []*rtp.Packet
				seq := uint16(65530)
				add := func(ts uint32, marker bool, payload []byte) {
					packets = append(packets, &rtp.Packet{Header: rtp.Header{SequenceNumber: seq, Timestamp: ts, Marker: marker}, Payload: payload})
					seq++
				}
				if reset {
					add(1, true, []byte{0x61, 1})
					add(2, false, []byte{0x7c, 0x81, 1})
					seq++ // Missing middle FU-A fragment forces sample-builder recovery.
					add(2, true, []byte{0x7c, 0x41, 3})
				}
				for i, payload := range payloads {
					add(3, i == len(payloads)-1, payload)
				}
				add(4, true, []byte{0x61, 4}) // Predictive frame cannot end recovery.
				add(5, false, []byte{0x67, 5})
				add(5, false, []byte{0x68, 5})
				add(5, true, []byte{0x65, 5})
				add(6, true, []byte{0x61, 6})
				index := 0
				b.readPackets("head/left", owner, func() (*rtp.Packet, error) {
					if index == len(packets) {
						return nil, io.EOF
					}
					p := packets[index]
					index++
					// Exercise the actual timeout/ForcePop path after a missing fragment.
					if reset && index == 3+len(payloads) {
						time.Sleep(110 * time.Millisecond)
					}
					return p, nil
				}, func() {})
				if len(s.queue) != 2 {
					t.Fatalf("delivered %d frames; wanted intact IDR and its successor", len(s.queue))
				}
				key := <-s.queue
				if key.flags != 3 || !bytes.Equal(key.data, []byte{0, 0, 0, 1, 0x67, 5, 0, 0, 0, 1, 0x68, 5, 0, 0, 0, 1, 0x65, 5}) {
					t.Fatalf("accepted damaged IDR or lost recovery flags: %+v", key)
				}
				if next := <-s.queue; next.flags != 0 || !bytes.Equal(next.data, []byte{0, 0, 0, 1, 0x61, 6}) {
					t.Fatalf("bad predictive successor: %+v", next)
				}
				if len(b.tracks) != 0 || len(b.sinks) != 0 {
					t.Fatal("reader EOF did not retire its track and sink")
				}
			})
		}
	}
}
