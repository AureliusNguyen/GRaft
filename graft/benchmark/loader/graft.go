package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strconv"
)

type graftClient struct {
	http      *http.Client
	addresses []string
	current   int
}

func connectGraft(addresses []string) (client, error) {
	return &graftClient{http: &http.Client{Transport: &http.Transport{}}, addresses: addresses}, nil
}

func (c *graftClient) write(ctx context.Context, key string, value int) error {
	return c.send(ctx, http.MethodPut, key, []byte(strconv.Itoa(value)))
}

func (c *graftClient) read(ctx context.Context, key string) error {
	return c.send(ctx, http.MethodGet, key, nil)
}

func (c *graftClient) send(ctx context.Context, method, key string, body []byte) error {
	err := c.attempt(ctx, method, key, body)

	if err != nil {
		c.current = (c.current + 1) % len(c.addresses)
	}

	return err
}

func (c *graftClient) attempt(ctx context.Context, method, key string, body []byte) error {
	url := fmt.Sprintf("http://%s/kv/%s", c.addresses[c.current], key)
	request, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))

	if err != nil {
		return err
	}

	response, err := c.http.Do(request)

	if err != nil {
		return err
	}

	defer response.Body.Close()

	if _, err := io.Copy(io.Discard, response.Body); err != nil {
		return err
	}

	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("status %d", response.StatusCode)
	}

	return nil
}
