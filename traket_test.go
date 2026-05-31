package traket

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func int64Ptr(value int64) *int64 {
	return &value
}

func testServer(t *testing.T, requests *[][]byte) *httptest.Server {
	t.Helper()

	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer sm_live_test" {
			t.Fatalf("missing authorization header")
		}

		var payload json.RawMessage
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatalf("invalid JSON body: %v", err)
		}

		*requests = append(*requests, []byte(payload))

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"accepted":1,"rejected":0,"results":[{"eventId":"evt_123","index":0,"status":"inserted"}]}`))
	}))
}

func TestNormalizeOpenAIUsage(t *testing.T) {
	usage := &OpenAIUsage{
		InputTokens: int64Ptr(100),
		InputTokensDetails: &OpenAIInputTokenDetails{
			CachedTokens: int64Ptr(40),
		},
		OutputTokens: int64Ptr(25),
		OutputTokensDetails: &OpenAIOutputTokenDetails{
			ReasoningTokens: int64Ptr(7),
		},
		TotalTokens: int64Ptr(125),
	}

	got := NormalizeOpenAIUsage(usage)
	want := NormalizedOpenAIUsage{
		CachedTokens:        40,
		InputTokens:         100,
		OutputTokens:        25,
		ReasoningTokens:     7,
		TotalTokens:         125,
		UncachedInputTokens: 60,
	}

	if got != want {
		t.Fatalf("NormalizeOpenAIUsage() = %#v, want %#v", got, want)
	}
}

func TestCaptureUsageStripsSensitiveMetadata(t *testing.T) {
	var requests [][]byte
	server := testServer(t, &requests)
	defer server.Close()

	client, err := NewClient(Options{
		Endpoint: server.URL,
		WriteKey: "sm_live_test",
	})
	if err != nil {
		t.Fatal(err)
	}

	if _, err := client.CaptureUsage(context.Background(), UsageCaptureEvent{
		Provider: "openai",
		Metadata: Metadata{
			"prompt": "do not send this",
			"region": "eu",
		},
		Model: "gpt-5.4-mini",
		Usage: &OpenAIUsage{
			InputTokens:  int64Ptr(10),
			OutputTokens: int64Ptr(4),
			TotalTokens:  int64Ptr(14),
		},
	}); err != nil {
		t.Fatal(err)
	}

	if _, err := client.Flush(context.Background()); err != nil {
		t.Fatal(err)
	}

	payloadText := string(requests[0])
	var payload struct {
		Events []map[string]any `json:"events"`
	}
	if err := json.Unmarshal(requests[0], &payload); err != nil {
		t.Fatal(err)
	}

	event := payload.Events[0]
	metadata := event["metadata"].(map[string]any)

	if _, ok := metadata["prompt"]; ok {
		t.Fatalf("sensitive metadata was sent")
	}
	if metadata["region"] != "eu" {
		t.Fatalf("metadata region = %v, want eu", metadata["region"])
	}
	if strings.Contains(payloadText, "do not send") {
		t.Fatalf("payload leaked sensitive metadata")
	}
	if event["idempotencyKey"] == "" {
		t.Fatalf("missing idempotency key")
	}
}

func TestTrackBatchSendsSanitizedEventsImmediately(t *testing.T) {
	var requests [][]byte
	server := testServer(t, &requests)
	defer server.Close()

	client, err := NewClient(Options{
		Endpoint: server.URL,
		WriteKey: "sm_live_test",
	})
	if err != nil {
		t.Fatal(err)
	}

	if _, err := client.TrackBatch(context.Background(), []UsageCaptureEvent{
		{
			Metadata: Metadata{"route": "api_generate"},
			Model:    "gpt-5.4-mini",
			Provider: "openai",
			Units: []UsageUnit{
				{Quantity: 1, UnitName: "request", UnitType: "request"},
			},
		},
		{
			Model:    "claude-sonnet-4-5",
			Provider: "anthropic",
			Status:   "success",
		},
	}); err != nil {
		t.Fatal(err)
	}

	var payload struct {
		Events []map[string]any `json:"events"`
	}
	if err := json.Unmarshal(requests[0], &payload); err != nil {
		t.Fatal(err)
	}

	if len(payload.Events) != 2 {
		t.Fatalf("event count = %d, want 2", len(payload.Events))
	}
	if payload.Events[0]["provider"] != "openai" {
		t.Fatalf("first provider = %v", payload.Events[0]["provider"])
	}
	if payload.Events[1]["provider"] != "anthropic" {
		t.Fatalf("second provider = %v", payload.Events[1]["provider"])
	}
}

func TestTrackOpenAISendsOnlyMeteringFields(t *testing.T) {
	var requests [][]byte
	server := testServer(t, &requests)
	defer server.Close()

	client, err := NewClient(Options{
		BatchSize: 1,
		Endpoint:  server.URL,
		WriteKey:  "sm_live_test",
	})
	if err != nil {
		t.Fatal(err)
	}

	response, err := TrackOpenAI(context.Background(), client, func(ctx context.Context) (map[string]any, error) {
		return map[string]any{
			"_request_id": "req_123",
			"id":          "resp_123",
			"model":       "gpt-5.4-mini",
			"output":      []string{"private output"},
			"usage": map[string]any{
				"input_tokens":  22,
				"output_tokens": 6,
				"total_tokens":  28,
				"input_tokens_details": map[string]any{
					"cached_tokens": 8,
				},
				"output_tokens_details": map[string]any{
					"reasoning_tokens": 2,
				},
			},
		}, nil
	}, OpenAIAttribution{
		ExternalCustomerID: "cus_external",
		PromptType:         "support_reply",
	})
	if err != nil {
		t.Fatal(err)
	}
	if response["id"] != "resp_123" {
		t.Fatalf("response id = %v", response["id"])
	}

	payloadText := string(requests[0])
	var payload struct {
		Events []map[string]any `json:"events"`
	}
	if err := json.Unmarshal(requests[0], &payload); err != nil {
		t.Fatal(err)
	}

	event := payload.Events[0]
	if event["providerRequestId"] != "req_123" {
		t.Fatalf("providerRequestId = %v", event["providerRequestId"])
	}
	if event["providerResponseId"] != "resp_123" {
		t.Fatalf("providerResponseId = %v", event["providerResponseId"])
	}
	if event["externalCustomerId"] != "cus_external" {
		t.Fatalf("externalCustomerId = %v", event["externalCustomerId"])
	}
	if _, ok := event["output"]; ok {
		t.Fatalf("provider output was sent")
	}
	if strings.Contains(payloadText, "private output") {
		t.Fatalf("payload leaked private output")
	}
}

func TestTrackOpenAIRecordsFailedCallsWithoutErrorMessagePayload(t *testing.T) {
	var requests [][]byte
	server := testServer(t, &requests)
	defer server.Close()

	client, err := NewClient(Options{
		BatchSize: 1,
		Endpoint:  server.URL,
		WriteKey:  "sm_live_test",
	})
	if err != nil {
		t.Fatal(err)
	}

	_, err = TrackOpenAI(context.Background(), client, func(ctx context.Context) (any, error) {
		return nil, errors.New("secret provider body")
	}, OpenAIAttribution{})
	if err == nil {
		t.Fatalf("expected provider error")
	}

	payloadText := string(requests[0])
	var payload struct {
		Events []map[string]any `json:"events"`
	}
	if err := json.Unmarshal(requests[0], &payload); err != nil {
		t.Fatal(err)
	}

	event := payload.Events[0]
	metadata := event["metadata"].(map[string]any)
	if event["status"] != "error" {
		t.Fatalf("status = %v", event["status"])
	}
	if metadata["error_type"] == "" {
		t.Fatalf("missing error type")
	}
	if strings.Contains(payloadText, "secret provider body") {
		t.Fatalf("payload leaked provider error message")
	}
}
