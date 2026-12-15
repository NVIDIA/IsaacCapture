// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"encoding/binary"
	"github.com/livekit/server-sdk-go/v2/pkg/samplebuilder"
	"github.com/pion/rtp"
	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"
	"testing"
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
	var a assembler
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
	var a assembler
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
	var a assembler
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
	sb := samplebuilder.New(1024, &codecs.H264Packet{}, 90000)
	pending := packetAge{}
	start := time.Now()
	for frame := 0; frame < 5; frame++ {
		now := start.Add(time.Duration(frame) * 200 * time.Millisecond)
		if pending.expired(now) {
			t.Fatal("idle interval treated as packet loss")
		}
		for fragment := 0; fragment < 2; fragment++ {
			seq := uint16(frame*2 + fragment)
			payload := []byte{0x7c, 0x81, 1}
			if fragment == 1 {
				payload = []byte{0x7c, 0x41, 2}
			}
			pending.push(seq, now)
			sb.Push(&rtp.Packet{Header: rtp.Header{SequenceNumber: seq, Timestamp: uint32(frame * 18000), Marker: fragment == 1}, Payload: payload})
			packets := sb.PopPackets()
			if pending.expired(now) {
				t.Fatal("fresh low-rate fragment expired")
			}
			for _, p := range packets {
				pending.remove(p.SequenceNumber)
			}
		}
		if len(pending) != 0 {
			t.Fatal("completed frame retained packet timer")
		}
	}
	pending.push(11, start)
	if !pending.expired(start.Add(101 * time.Millisecond)) {
		t.Fatal("stalled fragment not detected")
	}
	pending.clear()
	if pending.expired(start.Add(time.Second)) {
		t.Fatal("recovery timer not cleared")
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
