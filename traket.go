package traket

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

const DefaultEndpoint = "https://traket.ai/api/v1/usage/events"

var sensitiveMetadataKeyPattern = regexp.MustCompile(`(?i)(prompt|message|messages|input|output|response|completion|content|image|file|tool|argument|arguments|api[_-]?key|authorization|password|secret|token)`)

type Metadata map[string]any

type OpenAIInputTokenDetails struct {
	CachedTokens *int64 `json:"cached_tokens,omitempty"`
}

type OpenAIOutputTokenDetails struct {
	ReasoningTokens *int64 `json:"reasoning_tokens,omitempty"`
}

type OpenAIUsage struct {
	InputTokens         *int64                    `json:"input_tokens,omitempty"`
	InputTokensDetails  *OpenAIInputTokenDetails  `json:"input_tokens_details,omitempty"`
	OutputTokens        *int64                    `json:"output_tokens,omitempty"`
	OutputTokensDetails *OpenAIOutputTokenDetails `json:"output_tokens_details,omitempty"`
	TotalTokens         *int64                    `json:"total_tokens,omitempty"`
}

type NormalizedOpenAIUsage struct {
	CachedTokens        int64
	InputTokens         int64
	OutputTokens        int64
	ReasoningTokens     int64
	TotalTokens         int64
	UncachedInputTokens int64
}

type UsageUnit struct {
	BillableQuantity *float64 `json:"billableQuantity,omitempty"`
	Metadata         Metadata `json:"metadata,omitempty"`
	ProviderRawKey   string   `json:"providerRawKey,omitempty"`
	Quantity         float64  `json:"quantity"`
	UnitName         string   `json:"unitName"`
	UnitType         string   `json:"unitType"`
}

type UsageCost struct {
	Amount       float64  `json:"amount"`
	Currency     string   `json:"currency,omitempty"`
	Metadata     Metadata `json:"metadata,omitempty"`
	PriceVersion string   `json:"priceVersion,omitempty"`
	Source       string   `json:"source,omitempty"`
}

type UsageCaptureEvent struct {
	AttributionQuality string       `json:"attributionQuality,omitempty"`
	Cost               *UsageCost   `json:"cost,omitempty"`
	CustomerID         string       `json:"customerId,omitempty"`
	DurationMs         *int64       `json:"durationMs,omitempty"`
	Environment        string       `json:"environment,omitempty"`
	ExternalCustomerID string       `json:"externalCustomerId,omitempty"`
	Feature            string       `json:"feature,omitempty"`
	Granularity        string       `json:"granularity,omitempty"`
	IdempotencyKey     string       `json:"idempotencyKey,omitempty"`
	Metadata           Metadata     `json:"metadata,omitempty"`
	Model              string       `json:"model,omitempty"`
	OccurredAt         string       `json:"occurredAt,omitempty"`
	Operation          string       `json:"operation,omitempty"`
	PromptType         string       `json:"promptType,omitempty"`
	Provider           string       `json:"provider"`
	ProviderRequestID  string       `json:"providerRequestId,omitempty"`
	ProviderResponseID string       `json:"providerResponseId,omitempty"`
	Status             string       `json:"status,omitempty"`
	TraceID            string       `json:"traceId,omitempty"`
	Units              []UsageUnit  `json:"units,omitempty"`
	Usage              *OpenAIUsage `json:"usage,omitempty"`
}

type OpenAIAttribution struct {
	AttributionQuality string
	Cost               *UsageCost
	CustomerID         string
	Environment        string
	ExternalCustomerID string
	Feature            string
	Granularity        string
	IdempotencyKey     string
	Metadata           Metadata
	Model              string
	OccurredAt         string
	Operation          string
	PromptType         string
	ProviderRequestID  string
	ProviderResponseID string
	TraceID            string
	Units              []UsageUnit
}

type FlushResult struct {
	Accepted int            `json:"accepted"`
	Rejected int            `json:"rejected"`
	Results  []IngestResult `json:"results"`
}

type IngestResult struct {
	Error   string `json:"error,omitempty"`
	EventID string `json:"eventId,omitempty"`
	Index   int    `json:"index"`
	Status  string `json:"status"`
}

type Options struct {
	BatchSize     int
	Endpoint      string
	FlushInterval time.Duration
	HTTPClient    *http.Client
	WriteKey      string
}

type Client struct {
	batchSize     int
	endpoint      string
	flushInterval time.Duration
	httpClient    *http.Client
	writeKey      string

	mu    sync.Mutex
	queue []UsageCaptureEvent
	timer *time.Timer
}

type OpenAITracker struct {
	client *Client
}

func NewClient(options Options) (*Client, error) {
	if options.WriteKey == "" {
		return nil, errors.New("Traket write key is required")
	}

	endpoint := options.Endpoint
	if endpoint == "" {
		endpoint = DefaultEndpoint
	}

	batchSize := options.BatchSize
	if batchSize <= 0 {
		batchSize = 20
	}

	flushInterval := options.FlushInterval
	if flushInterval <= 0 {
		flushInterval = 5 * time.Second
	}

	httpClient := options.HTTPClient
	if httpClient == nil {
		httpClient = http.DefaultClient
	}

	return &Client{
		batchSize:     batchSize,
		endpoint:      endpoint,
		flushInterval: flushInterval,
		httpClient:    httpClient,
		writeKey:      options.WriteKey,
	}, nil
}

func CreateMargins(options Options) (*Client, error) {
	return NewClient(options)
}

func NormalizeOpenAIUsage(usage *OpenAIUsage) NormalizedOpenAIUsage {
	inputTokens := nonNegativeInt64(ptrValue(usageInputTokens(usage)))
	cachedTokens := minInt64(inputTokens, nonNegativeInt64(ptrValue(usageCachedTokens(usage))))
	outputTokens := nonNegativeInt64(ptrValue(usageOutputTokens(usage)))
	reasoningTokens := nonNegativeInt64(ptrValue(usageReasoningTokens(usage)))

	totalTokens := inputTokens + outputTokens
	if usageTotalTokens(usage) != nil {
		totalTokens = nonNegativeInt64(ptrValue(usageTotalTokens(usage)))
	}

	return NormalizedOpenAIUsage{
		CachedTokens:        cachedTokens,
		InputTokens:         inputTokens,
		OutputTokens:        outputTokens,
		ReasoningTokens:     reasoningTokens,
		TotalTokens:         totalTokens,
		UncachedInputTokens: maxInt64(0, inputTokens-cachedTokens),
	}
}

func (c *Client) Track(ctx context.Context, event UsageCaptureEvent) (*FlushResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	prepared := c.prepareEventForTransport(event)

	c.mu.Lock()
	c.queue = append(c.queue, prepared)

	if len(c.queue) >= c.batchSize {
		events := c.drainQueueLocked()
		c.mu.Unlock()
		return c.sendEvents(ctx, events)
	}

	c.scheduleFlushLocked()
	c.mu.Unlock()

	return nil, nil
}

func (c *Client) CaptureUsage(ctx context.Context, event UsageCaptureEvent) (*FlushResult, error) {
	return c.Track(ctx, event)
}

func (c *Client) TrackBatch(ctx context.Context, events []UsageCaptureEvent) (*FlushResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	if len(events) == 0 || len(events) > 100 {
		return nil, errors.New("TrackBatch expects between 1 and 100 events")
	}

	prepared := make([]UsageCaptureEvent, 0, len(events))
	for _, event := range events {
		prepared = append(prepared, c.prepareEventForTransport(event))
	}

	return c.sendEvents(ctx, prepared)
}

func (c *Client) Flush(ctx context.Context) (*FlushResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	c.mu.Lock()
	events := c.drainQueueLocked()
	c.mu.Unlock()

	if len(events) == 0 {
		return nil, nil
	}

	return c.sendEvents(ctx, events)
}

func (c *Client) OpenAI() OpenAITracker {
	return OpenAITracker{client: c}
}

func (tracker OpenAITracker) Track(ctx context.Context, call func(context.Context) (any, error), attribution OpenAIAttribution) (any, error) {
	return tracker.client.TrackOpenAI(ctx, call, attribution)
}

func (c *Client) TrackOpenAI(ctx context.Context, call func(context.Context) (any, error), attribution OpenAIAttribution) (any, error) {
	return TrackOpenAI[any](ctx, c, call, attribution)
}

func TrackOpenAI[T any](ctx context.Context, client *Client, call func(context.Context) (T, error), attribution OpenAIAttribution) (T, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	started := time.Now()
	response, err := call(ctx)
	if err != nil {
		event := attribution.toEvent()
		event.DurationMs = durationMs(started)
		event.Metadata = mergeMetadata(attribution.Metadata, Metadata{
			"error_type": fmt.Sprintf("%T", err),
		})
		if event.Operation == "" {
			event.Operation = "responses.create"
		}
		event.Provider = "openai"
		event.Status = "error"

		_, _ = client.Track(ctx, event)
		return response, err
	}

	event := attribution.toEvent()
	event.DurationMs = durationMs(started)
	if event.Model == "" {
		event.Model = responseString(response, "model", "Model")
	}
	if event.Operation == "" {
		event.Operation = "responses.create"
	}
	event.Provider = "openai"
	if event.ProviderRequestID == "" {
		event.ProviderRequestID = responseString(response, "_request_id", "request_id", "RequestID")
	}
	if event.ProviderResponseID == "" {
		event.ProviderResponseID = responseString(response, "id", "ID")
	}
	event.Status = responseStatus(response)
	event.Usage = usageFromResponse(response)

	_, trackErr := client.Track(ctx, event)
	return response, trackErr
}

func (a OpenAIAttribution) toEvent() UsageCaptureEvent {
	return UsageCaptureEvent{
		AttributionQuality: a.AttributionQuality,
		Cost:               a.Cost,
		CustomerID:         a.CustomerID,
		Environment:        a.Environment,
		ExternalCustomerID: a.ExternalCustomerID,
		Feature:            a.Feature,
		Granularity:        a.Granularity,
		IdempotencyKey:     a.IdempotencyKey,
		Metadata:           a.Metadata,
		Model:              a.Model,
		OccurredAt:         a.OccurredAt,
		Operation:          a.Operation,
		PromptType:         a.PromptType,
		ProviderRequestID:  a.ProviderRequestID,
		ProviderResponseID: a.ProviderResponseID,
		TraceID:            a.TraceID,
		Units:              a.Units,
	}
}

func (c *Client) prepareEventForTransport(event UsageCaptureEvent) UsageCaptureEvent {
	if event.IdempotencyKey == "" {
		event.IdempotencyKey = makeIdempotencyKey()
	}
	if event.OccurredAt == "" {
		event.OccurredAt = time.Now().UTC().Format(time.RFC3339Nano)
	}

	return sanitizeEventForTransport(event)
}

func (c *Client) sendEvents(ctx context.Context, events []UsageCaptureEvent) (*FlushResult, error) {
	payload := struct {
		Events []UsageCaptureEvent `json:"events"`
	}{Events: events}

	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}

	req.Header.Set("Authorization", "Bearer "+c.writeKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		message, _ := io.ReadAll(resp.Body)
		if len(message) > 0 {
			return nil, fmt.Errorf("Traket ingest failed with %d: %s", resp.StatusCode, string(message))
		}
		return nil, fmt.Errorf("Traket ingest failed with %d", resp.StatusCode)
	}

	var result FlushResult
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	return &result, nil
}

func (c *Client) scheduleFlushLocked() {
	if c.timer != nil || len(c.queue) == 0 {
		return
	}

	c.timer = time.AfterFunc(c.flushInterval, func() {
		_, _ = c.Flush(context.Background())
	})
}

func (c *Client) drainQueueLocked() []UsageCaptureEvent {
	if c.timer != nil {
		c.timer.Stop()
		c.timer = nil
	}

	events := c.queue
	c.queue = nil
	return events
}

func sanitizeEventForTransport(event UsageCaptureEvent) UsageCaptureEvent {
	event.Metadata = sanitizeMetadata(event.Metadata)
	event.Usage = sanitizeOpenAIUsage(event.Usage)

	if event.Cost != nil {
		cost := *event.Cost
		cost.Metadata = sanitizeMetadata(cost.Metadata)
		event.Cost = &cost
	}

	if len(event.Units) > 0 {
		units := make([]UsageUnit, 0, len(event.Units))
		for _, unit := range event.Units {
			unit.Metadata = sanitizeMetadata(unit.Metadata)
			units = append(units, unit)
		}
		event.Units = units
	}

	return event
}

func sanitizeMetadata(metadata Metadata) Metadata {
	if len(metadata) == 0 {
		return nil
	}

	output := Metadata{}
	index := 0
	for rawKey, rawValue := range metadata {
		if index >= 24 {
			break
		}
		index++

		key := strings.TrimSpace(rawKey)
		if key == "" || sensitiveMetadataKeyPattern.MatchString(key) {
			continue
		}

		if sanitized, ok := sanitizeScalar(rawValue); ok {
			if len(key) > 64 {
				key = key[:64]
			}
			output[key] = sanitized
		}
	}

	if len(output) == 0 {
		return nil
	}

	return output
}

func sanitizeScalar(value any) (any, bool) {
	switch typed := value.(type) {
	case nil:
		return nil, true
	case string:
		if len(typed) > 512 {
			return typed[:512], true
		}
		return typed, true
	case bool:
		return typed, true
	case int:
		return typed, true
	case int8:
		return typed, true
	case int16:
		return typed, true
	case int32:
		return typed, true
	case int64:
		return typed, true
	case uint:
		return typed, true
	case uint8:
		return typed, true
	case uint16:
		return typed, true
	case uint32:
		return typed, true
	case uint64:
		return typed, true
	case float32:
		return typed, true
	case float64:
		return typed, true
	case json.Number:
		return typed, true
	default:
		return nil, false
	}
}

func sanitizeOpenAIUsage(usage *OpenAIUsage) *OpenAIUsage {
	if usage == nil {
		return nil
	}

	return &OpenAIUsage{
		InputTokens: copyInt64Pointer(usage.InputTokens),
		InputTokensDetails: &OpenAIInputTokenDetails{
			CachedTokens: copyInt64Pointer(usageCachedTokens(usage)),
		},
		OutputTokens: copyInt64Pointer(usage.OutputTokens),
		OutputTokensDetails: &OpenAIOutputTokenDetails{
			ReasoningTokens: copyInt64Pointer(usageReasoningTokens(usage)),
		},
		TotalTokens: copyInt64Pointer(usage.TotalTokens),
	}
}

func mergeMetadata(base Metadata, extra Metadata) Metadata {
	merged := Metadata{}
	for key, value := range base {
		merged[key] = value
	}
	for key, value := range extra {
		merged[key] = value
	}
	return merged
}

func responseStatus(response any) string {
	status := responseString(response, "status", "Status")
	switch status {
	case "cancelled", "error", "timeout":
		return status
	default:
		return "success"
	}
}

func responseString(response any, names ...string) string {
	value := valueByNames(response, names...)
	if typed, ok := value.(string); ok {
		return typed
	}

	rv := reflect.ValueOf(value)
	for rv.IsValid() && (rv.Kind() == reflect.Pointer || rv.Kind() == reflect.Interface) {
		if rv.IsNil() {
			return ""
		}
		rv = rv.Elem()
	}
	if rv.IsValid() && rv.Kind() == reflect.String {
		return rv.String()
	}

	return ""
}

func usageFromResponse(response any) *OpenAIUsage {
	return openAIUsageFromAny(valueByNames(response, "usage", "Usage"))
}

func openAIUsageFromAny(value any) *OpenAIUsage {
	if value == nil {
		return nil
	}

	switch typed := value.(type) {
	case OpenAIUsage:
		usage := typed
		return &usage
	case *OpenAIUsage:
		if typed == nil {
			return nil
		}
		usage := *typed
		return &usage
	}

	usage := &OpenAIUsage{
		InputTokens:  int64PointerFromAny(valueByNames(value, "input_tokens", "InputTokens")),
		OutputTokens: int64PointerFromAny(valueByNames(value, "output_tokens", "OutputTokens")),
		TotalTokens:  int64PointerFromAny(valueByNames(value, "total_tokens", "TotalTokens")),
	}

	inputDetails := valueByNames(value, "input_tokens_details", "InputTokensDetails")
	if inputDetails != nil {
		usage.InputTokensDetails = &OpenAIInputTokenDetails{
			CachedTokens: int64PointerFromAny(valueByNames(inputDetails, "cached_tokens", "CachedTokens")),
		}
	}

	outputDetails := valueByNames(value, "output_tokens_details", "OutputTokensDetails")
	if outputDetails != nil {
		usage.OutputTokensDetails = &OpenAIOutputTokenDetails{
			ReasoningTokens: int64PointerFromAny(valueByNames(outputDetails, "reasoning_tokens", "ReasoningTokens")),
		}
	}

	if usage.InputTokens == nil &&
		usage.OutputTokens == nil &&
		usage.TotalTokens == nil &&
		usage.InputTokensDetails == nil &&
		usage.OutputTokensDetails == nil {
		return nil
	}

	return usage
}

func valueByNames(value any, names ...string) any {
	if value == nil {
		return nil
	}

	if typed, ok := value.(map[string]any); ok {
		for _, name := range names {
			if field, ok := typed[name]; ok {
				return field
			}
		}
		return nil
	}

	rv := reflect.ValueOf(value)
	for rv.Kind() == reflect.Pointer || rv.Kind() == reflect.Interface {
		if rv.IsNil() {
			return nil
		}
		rv = rv.Elem()
	}

	switch rv.Kind() {
	case reflect.Map:
		if rv.Type().Key().Kind() != reflect.String {
			return nil
		}
		for _, name := range names {
			field := rv.MapIndex(reflect.ValueOf(name))
			if field.IsValid() {
				return field.Interface()
			}
		}
	case reflect.Struct:
		for _, name := range names {
			field := rv.FieldByName(name)
			if field.IsValid() && field.CanInterface() {
				return field.Interface()
			}
		}
	}

	return nil
}

func int64PointerFromAny(value any) *int64 {
	if value == nil {
		return nil
	}

	switch typed := value.(type) {
	case int:
		converted := int64(typed)
		return &converted
	case int8:
		converted := int64(typed)
		return &converted
	case int16:
		converted := int64(typed)
		return &converted
	case int32:
		converted := int64(typed)
		return &converted
	case int64:
		converted := typed
		return &converted
	case uint:
		converted := int64(typed)
		return &converted
	case uint8:
		converted := int64(typed)
		return &converted
	case uint16:
		converted := int64(typed)
		return &converted
	case uint32:
		converted := int64(typed)
		return &converted
	case uint64:
		converted := int64(typed)
		return &converted
	case float32:
		converted := int64(math.Round(float64(typed)))
		return &converted
	case float64:
		converted := int64(math.Round(typed))
		return &converted
	case json.Number:
		if parsed, err := strconv.ParseFloat(string(typed), 64); err == nil {
			converted := int64(math.Round(parsed))
			return &converted
		}
	}

	rv := reflect.ValueOf(value)
	for rv.Kind() == reflect.Pointer || rv.Kind() == reflect.Interface {
		if rv.IsNil() {
			return nil
		}
		rv = rv.Elem()
	}

	switch rv.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		converted := rv.Int()
		return &converted
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		converted := int64(rv.Uint())
		return &converted
	case reflect.Float32, reflect.Float64:
		converted := int64(math.Round(rv.Float()))
		return &converted
	}

	return nil
}

func makeIdempotencyKey() string {
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err == nil {
		bytes[6] = (bytes[6] & 0x0f) | 0x40
		bytes[8] = (bytes[8] & 0x3f) | 0x80

		encoded := hex.EncodeToString(bytes[:])
		return encoded[0:8] + "-" + encoded[8:12] + "-" + encoded[12:16] + "-" + encoded[16:20] + "-" + encoded[20:32]
	}

	return fmt.Sprintf("evt_%d", time.Now().UnixNano())
}

func durationMs(started time.Time) *int64 {
	value := time.Since(started).Milliseconds()
	return &value
}

func copyInt64Pointer(value *int64) *int64 {
	if value == nil {
		return nil
	}
	copied := *value
	return &copied
}

func ptrValue(value *int64) int64 {
	if value == nil {
		return 0
	}
	return *value
}

func nonNegativeInt64(value int64) int64 {
	if value < 0 {
		return 0
	}
	return value
}

func minInt64(left int64, right int64) int64 {
	if left < right {
		return left
	}
	return right
}

func maxInt64(left int64, right int64) int64 {
	if left > right {
		return left
	}
	return right
}

func usageInputTokens(usage *OpenAIUsage) *int64 {
	if usage == nil {
		return nil
	}
	return usage.InputTokens
}

func usageCachedTokens(usage *OpenAIUsage) *int64 {
	if usage == nil || usage.InputTokensDetails == nil {
		return nil
	}
	return usage.InputTokensDetails.CachedTokens
}

func usageOutputTokens(usage *OpenAIUsage) *int64 {
	if usage == nil {
		return nil
	}
	return usage.OutputTokens
}

func usageReasoningTokens(usage *OpenAIUsage) *int64 {
	if usage == nil || usage.OutputTokensDetails == nil {
		return nil
	}
	return usage.OutputTokensDetails.ReasoningTokens
}

func usageTotalTokens(usage *OpenAIUsage) *int64 {
	if usage == nil {
		return nil
	}
	return usage.TotalTokens
}
