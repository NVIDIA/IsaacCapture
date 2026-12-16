// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"encoding/binary"
	"errors"
	"io"
	"net"
	"os"
	"time"

	lksdk "github.com/livekit/server-sdk-go/v2"
)

func readManagedToken(r io.Reader) ([]byte, error) {
	var size uint32
	if err := binary.Read(r, binary.LittleEndian, &size); err != nil {
		return nil, err
	}
	if size == 0 || size > 16384 {
		return nil, errors.New("invalid managed credential size")
	}
	token := make([]byte, size)
	_, err := io.ReadFull(r, token)
	return token, err
}

func managedControl(fd int) (net.Conn, []byte, error) {
	file := os.NewFile(uintptr(fd), "livekit-parent")
	if file == nil {
		return nil, nil, errors.New("invalid parent control descriptor")
	}
	control, err := net.FileConn(file)
	file.Close()
	if err != nil {
		return nil, nil, err
	}
	control.SetReadDeadline(time.Now().Add(5 * time.Second))
	token, err := readManagedToken(control)
	if err != nil {
		control.Close()
		return nil, nil, err
	}
	control.SetReadDeadline(time.Time{})
	return control, token, nil
}

func watchParent(control net.Conn, done <-chan struct{}, shutdown, lost func()) {
	var command [1]byte
	n, err := control.Read(command[:])
	if err == nil && n == 1 && command[0] == 'Q' {
		shutdown()
		return
	}
	select {
	case <-done:
	default:
		lost()
	}
}

func (b *bridge) selection(publisher, track string) string {
	if b.managed {
		return publisher + "\n" + track
	}
	return track
}

func (b *bridge) wanted(publisher, track string) bool {
	if !b.managed {
		return publisher == b.publisher && b.allowed[track]
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.sinks[b.selection(publisher, track)] != nil
}

func (b *bridge) observe(pub *lksdk.RemoteTrackPublication, participant *lksdk.RemoteParticipant) {
	if !b.managed {
		if b.wanted(participant.Identity(), pub.Name()) {
			if err := pub.SetSubscribed(true); err != nil {
				log.Error("Cannot subscribe", "track", pub.Name(), "error", err)
			}
		}
		return
	}
	key := b.selection(participant.Identity(), pub.Name())
	b.mu.Lock()
	b.publications[key] = pub
	b.mu.Unlock()
	b.refresh(key)
}

// Serialize signaling updates, but never hold the packet-delivery mutex over a network write.
func (b *bridge) refresh(key string) {
	if !b.managed {
		return
	}
	b.subscriptionMu.Lock()
	defer b.subscriptionMu.Unlock()
	b.mu.Lock()
	publication := b.publications[key]
	wanted := b.sinks[key] != nil
	b.mu.Unlock()
	if publication != nil {
		if err := publication.SetSubscribed(wanted); err != nil {
			log.Error("Cannot update subscription", "error", err)
		}
	}
}

func (b *bridge) forget(pub *lksdk.RemoteTrackPublication, participant *lksdk.RemoteParticipant) {
	if !b.managed {
		return
	}
	key := b.selection(participant.Identity(), pub.Name())
	b.mu.Lock()
	if b.publications[key] == pub {
		delete(b.publications, key)
	}
	b.mu.Unlock()
}
