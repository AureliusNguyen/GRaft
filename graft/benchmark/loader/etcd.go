package main

import (
	"context"
	"strconv"
	"time"

	clientv3 "go.etcd.io/etcd/client/v3"
	"go.uber.org/zap"
)

type etcdClient struct {
	kv *clientv3.Client
}

func connectEtcd(addresses []string) (client, error) {
	kv, err := clientv3.New(clientv3.Config{Endpoints: addresses, DialTimeout: 5 * time.Second, Logger: zap.NewNop()})

	return &etcdClient{kv}, err
}

func (c *etcdClient) write(ctx context.Context, key string, value int) error {
	_, err := c.kv.Put(ctx, key, strconv.Itoa(value))

	return err
}

func (c *etcdClient) read(ctx context.Context, key string) error {
	_, err := c.kv.Get(ctx, key)

	return err
}
