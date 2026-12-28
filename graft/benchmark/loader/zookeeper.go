package main

import (
	"context"
	"errors"
	"strconv"
	"time"

	"github.com/go-zookeeper/zk"
)

const sessionTimeout = 10 * time.Second

type zooKeeperClient struct {
	conn *zk.Conn
}

type silence struct{}

func (silence) Printf(string, ...interface{}) {}

func connectZooKeeper(addresses []string) (client, error) {
	conn, _, err := zk.Connect(addresses, sessionTimeout, zk.WithLogger(silence{}))

	return &zooKeeperClient{conn}, err
}

func (c *zooKeeperClient) write(_ context.Context, key string, value int) error {
	path, data := "/"+key, []byte(strconv.Itoa(value))
	_, err := c.conn.Set(path, data, -1)

	if errors.Is(err, zk.ErrNoNode) {
		_, err = c.conn.Create(path, data, 0, zk.WorldACL(zk.PermAll))
	}

	return err
}

// A ZooKeeper read may be stale unless a sync comes first. GRaft and etcd never answer with old data.
func (c *zooKeeperClient) read(_ context.Context, key string) error {
	if _, err := c.conn.Sync("/" + key); err != nil {
		return err
	}

	_, _, err := c.conn.Get("/" + key)

	return err
}
