// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"net"
	"testing"
	"time"

	"github.com/pion/webrtc/v4"
)

func TestManagedCredentialFraming(t *testing.T) {
	for _, size := range []uint32{0, 16385, 4} {
		var data bytes.Buffer
		binary.Write(&data, binary.LittleEndian, size)
		data.WriteString("abc")
		if _, err := readManagedToken(&data); err == nil {
			t.Fatal("invalid credential frame accepted")
		}
	}
	var data bytes.Buffer
	binary.Write(&data, binary.LittleEndian, uint32(3))
	data.WriteString("abc")
	token, err := readManagedToken(&data)
	if err != nil || string(token) != "abc" {
		t.Fatal("credential framing failed")
	}
}

func TestParentLifetime(t *testing.T) {
	for _, shutdown := range []bool{false, true} {
		parent, child := net.Pipe()
		done, exited, lost := make(chan struct{}), make(chan struct{}), make(chan struct{})
		go func() { watchParent(child, done, func() {}, func() { close(lost) }); close(exited) }()
		if shutdown {
			close(done)
		}
		parent.Close()
		select {
		case <-exited:
		case <-time.After(time.Second):
			t.Fatal("parent loss not observed")
		}
		select {
		case <-lost:
			if shutdown {
				t.Fatal("normal shutdown reported parent crash")
			}
		default:
			if !shutdown {
				t.Fatal("parent crash missed")
			}
		}
		child.Close()
	}
}

func TestManagedDynamicSelection(t *testing.T) {
	b := &bridge{managed: true, sinks: map[string]*sink{}, tracks: map[string]*webrtc.TrackRemote{}, plis: map[string]func(){}}
	var clients []net.Conn
	var workers []chan struct{}
	for _, pub := range []string{"robot-a", "robot-b"} {
		client, server := net.Pipe()
		clients = append(clients, client)
		done := make(chan struct{})
		workers = append(workers, done)
		go func() { b.serve(context.Background(), server); close(done) }()
		client.SetDeadline(time.Now().Add(2 * time.Second))
		if _, err := io.WriteString(client, pub+"\nhead/left\n"); err != nil {
			t.Fatal(err)
		}
		deadline := time.Now().Add(time.Second)
		for !b.wanted(pub, "head/left") && time.Now().Before(deadline) {
			time.Sleep(time.Millisecond)
		}
		if !b.wanted(pub, "head/left") {
			t.Fatal("dynamic subscription not registered")
		}
	}
	if b.selection("robot-a", "head/left") == b.selection("robot-b", "head/left") {
		t.Fatal("publisher identities collided")
	}
	clients[0].Close()
	select {
	case <-workers[0]:
	case <-time.After(time.Second):
		t.Fatal("subscription did not close")
	}
	if b.wanted("robot-a", "head/left") || !b.wanted("robot-b", "head/left") {
		t.Fatal("subscription removal affected another publisher")
	}
	clients[1].Close()
	select {
	case <-workers[1]:
	case <-time.After(time.Second):
		t.Fatal("subscription did not close")
	}
}

func TestParentRequestsGracefulShutdown(t *testing.T) {
	parent, child := net.Pipe()
	defer parent.Close()
	defer child.Close()
	shutdown := make(chan struct{})
	lost := make(chan struct{})
	go watchParent(child, make(chan struct{}), func() { close(shutdown) }, func() { close(lost) })
	if _, err := parent.Write([]byte{'Q'}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-shutdown:
	case <-time.After(time.Second):
		t.Fatal("graceful shutdown not requested")
	}
	select {
	case <-lost:
		t.Fatal("graceful shutdown treated as parent crash")
	default:
	}
}
