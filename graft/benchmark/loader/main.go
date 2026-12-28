// Puts the same load on GRaft, etcd or ZooKeeper and prints when each request started and ended.
// loader <graft|etcd|zookeeper> <write|read> <clients> <seconds> <retry_ms> <host:port>...
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"sync"
	"time"
)

const (
	operationTimeout = 10 * time.Second
	retryPause       = 20 * time.Millisecond
)

type client interface {
	write(ctx context.Context, key string, value int) error
	read(ctx context.Context, key string) error
}

type sample struct {
	StartedAt float64 `json:"started_at"`
	EndedAt   float64 `json:"ended_at"`
	Answered  bool    `json:"answered"`
}

var connectors = map[string]func(addresses []string) (client, error){
	"graft":     connectGraft,
	"etcd":      connectEtcd,
	"zookeeper": connectZooKeeper,
}

func answered(attemptTimeout time.Duration, attempt func(ctx context.Context) error) bool {
	deadline := time.Now().Add(operationTimeout)

	for time.Now().Before(deadline) {
		ctx, cancel := context.WithTimeout(context.Background(), attemptTimeout)
		err := attempt(ctx)
		cancel()

		if err == nil {
			return true
		}

		time.Sleep(retryPause)
	}

	return false
}

func runClient(c client, operation, key string, began time.Time, length, attemptTimeout time.Duration) []sample {
	samples := []sample{}

	for number := 0; time.Since(began) < length; number++ {
		started := time.Since(began)
		ok := answered(attemptTimeout, func(ctx context.Context) error {
			if operation == "write" {
				return c.write(ctx, key, number)
			}

			return c.read(ctx, key)
		})
		samples = append(samples, sample{started.Seconds(), time.Since(began).Seconds(), ok})
	}

	return samples
}

func runLoad(clients []client, operation string, length, attemptTimeout time.Duration) []sample {
	runs := make([][]sample, len(clients))
	began := time.Now()
	var group sync.WaitGroup

	for i, c := range clients {
		group.Go(func() { runs[i] = runClient(c, operation, keyOf(i), began, length, attemptTimeout) })
	}

	group.Wait()
	samples := []sample{}

	for _, run := range runs {
		samples = append(samples, run...)
	}

	return samples
}

func keyOf(number int) string {
	return "key" + strconv.Itoa(number)
}

func connectAll(connect func([]string) (client, error), count int, addresses []string) ([]client, error) {
	clients := make([]client, count)

	for i := range clients {
		c, err := connect(addresses)

		if err != nil {
			return nil, err
		}

		if !answered(time.Second, func(ctx context.Context) error { return c.write(ctx, keyOf(i), 0) }) {
			return nil, fmt.Errorf("the first write of client %d got no answer", i)
		}

		clients[i] = c
	}

	return clients, nil
}

func run(arguments []string) error {
	if len(arguments) < 6 || connectors[arguments[0]] == nil || (arguments[1] != "write" && arguments[1] != "read") {
		return fmt.Errorf("use: loader graft|etcd|zookeeper write|read clients seconds retry_ms host:port...")
	}

	count, countErr := strconv.Atoi(arguments[2])
	seconds, secondsErr := strconv.Atoi(arguments[3])

	retry, retryErr := strconv.Atoi(arguments[4])

	if countErr != nil || secondsErr != nil || retryErr != nil || count < 1 || seconds < 1 || retry < 1 {
		return fmt.Errorf("clients, seconds and retry_ms must be whole numbers above 0")
	}

	clients, err := connectAll(connectors[arguments[0]], count, arguments[5:])

	if err != nil {
		return err
	}

	samples := runLoad(clients, arguments[1], time.Duration(seconds)*time.Second, time.Duration(retry)*time.Millisecond)

	return json.NewEncoder(os.Stdout).Encode(samples)
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
