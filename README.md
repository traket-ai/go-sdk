# Traket Go SDK

Server-side AI usage metering for Traket. The SDK sends model, token, cost,
feature, and customer attribution to the Traket ingest API without sending
prompts, outputs, provider headers, API keys, or full provider responses.

## Install

```bash
go get github.com/traketai/traket-go
```

## Quickstart

```go
package main

import (
	"context"
	"os"

	traket "github.com/traketai/traket-go"
)

func main() {
	client, err := traket.NewClient(traket.Options{
		WriteKey: os.Getenv("TRAKET_WRITE_KEY"),
		Endpoint: os.Getenv("TRAKET_ENDPOINT"),
	})
	if err != nil {
		panic(err)
	}

	_, err = client.Track(context.Background(), traket.UsageCaptureEvent{
		Provider:           "openai",
		ExternalCustomerID: "user_123",
		Feature:            "generate_blog_post",
		Model:              "gpt-5.4-mini",
		Cost: &traket.UsageCost{
			Amount:   0.0042,
			Currency: "usd",
			Source:   "manual_override",
		},
	})
	if err != nil {
		panic(err)
	}

	_, _ = client.Flush(context.Background())
}
```

`TRAKET_ENDPOINT` is optional for hosted Traket and defaults to
`https://traket.ai/api/v1/usage/events`.

## Wrap OpenAI calls

```go
response, err := traket.TrackOpenAI(ctx, client, func(ctx context.Context) (any, error) {
	return openaiClient.Responses.New(ctx, request)
}, traket.OpenAIAttribution{
	ExternalCustomerID: userID,
	Environment:        "production",
	Feature:            "generate_blog_post",
	PromptType:         "blog_post",
})
```

The wrapper returns the original response. It records request IDs, response ID,
model, duration, status, and OpenAI usage fields when those values are present.
If the provider call returns an error, it records an error event without the
error message payload and returns the original error.

## Batch tracking

```go
_, err := client.TrackBatch(ctx, []traket.UsageCaptureEvent{
	{
		Provider:           "openai",
		Model:              "gpt-5.4-mini",
		ExternalCustomerID: "user_123",
		Feature:            "support_reply",
	},
	{
		Provider: "anthropic",
		Model:    "claude-sonnet-4-5",
		Status:   "success",
	},
})
```

The ingest API accepts 1 to 100 events per batch. `CaptureUsage` is kept as an
alias for `Track`.

## Privacy contract

Only send scalar operational metadata such as region, route, tenant tier, or
experiment name. Never send prompts, messages, model outputs, images, files,
tool arguments, provider response bodies, provider headers, API keys,
authorization headers, passwords, secrets, or tokens.

The SDK strips metadata keys that look sensitive, but caller code should still
pass an allowlist.

## Publish the Go module

Go modules are not uploaded to a central package registry. To publish this SDK:

1. Create a public repository at `github.com/traketai/traket-go`.
2. Copy the contents of `packages/sdk-go` to that repository root.
3. Commit the files.
4. Tag a semantic version.
5. Push the branch and tag.

```bash
git tag v0.1.0
git push origin main --tags
```

Then verify the module from another project:

```bash
go clean -modcache
go get github.com/traketai/traket-go@v0.1.0
go test ./...
```

If you keep this as a public subdirectory module in a monorepo, change the
`module` path in `go.mod` to the public repository path plus `/packages/sdk-go`
and tag releases with the subdirectory prefix, for example
`packages/sdk-go/v0.1.0`.
