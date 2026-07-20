package openai

import (
	"strings"
	"testing"

	"github.com/tidwall/gjson"
)

func TestShouldBridgeChatToImages(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		body  string
		want  bool
	}{
		{
			name: "gpt-image-2",
			body: `{"model":"gpt-image-2","messages":[{"role":"user","content":"hi"}]}`,
			want: true,
		},
		{
			name: "gpt-image-1.5 prefixed",
			body: `{"model":"openai/gpt-image-1.5","messages":[{"role":"user","content":"hi"}]}`,
			want: true,
		},
		{
			name: "grok imagine",
			body: `{"model":"grok-imagine-image","messages":[{"role":"user","content":"hi"}]}`,
			want: true,
		},
		{
			name: "normal chat model",
			body: `{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`,
			want: false,
		},
		{
			name: "empty model",
			body: `{"messages":[{"role":"user","content":"hi"}]}`,
			want: false,
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := shouldBridgeChatToImages([]byte(tc.body))
			if got != tc.want {
				t.Fatalf("shouldBridgeChatToImages() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestExtractChatImagesBridgeRequest_NomiShape(t *testing.T) {
	t.Parallel()

	body := `{
		"model": "gpt-image-2",
		"stream": false,
		"messages": [{
			"role": "user",
			"content": [
				{"type": "text", "text": "make it cyberpunk"},
				{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
				{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}
			]
		}]
	}`

	req, err := extractChatImagesBridgeRequest([]byte(body))
	if err != nil {
		t.Fatalf("extractChatImagesBridgeRequest() error = %v", err)
	}
	if req.Model != "gpt-image-2" {
		t.Fatalf("model = %q, want gpt-image-2", req.Model)
	}
	if req.Prompt != "make it cyberpunk" {
		t.Fatalf("prompt = %q, want make it cyberpunk", req.Prompt)
	}
	if len(req.Images) != 2 {
		t.Fatalf("images len = %d, want 2 (%v)", len(req.Images), req.Images)
	}
	if !strings.HasPrefix(req.Images[0], "data:image/png;base64,") {
		t.Fatalf("images[0] = %q, want data url", req.Images[0])
	}
	if req.Images[1] != "https://example.com/ref.png" {
		t.Fatalf("images[1] = %q", req.Images[1])
	}
}

func TestExtractChatImagesBridgeRequest_RequiresPrompt(t *testing.T) {
	t.Parallel()

	body := `{
		"model": "gpt-image-2",
		"messages": [{
			"role": "user",
			"content": [
				{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
			]
		}]
	}`
	_, err := extractChatImagesBridgeRequest([]byte(body))
	if err == nil {
		t.Fatal("expected error for missing prompt")
	}
}

func TestBuildChatImagesBridgeImageRequest_EditAndGenerate(t *testing.T) {
	t.Parallel()

	// generate
	gen := buildChatImagesBridgeImageRequest(chatImagesBridgeRequest{
		Model:  "gpt-image-2",
		Prompt: "a cat",
	})
	if gjson.GetBytes(gen, "model").String() != "gpt-image-2" {
		t.Fatalf("generate model = %s", gjson.GetBytes(gen, "model").String())
	}
	if gjson.GetBytes(gen, "prompt").String() != "a cat" {
		t.Fatalf("generate prompt = %s", gjson.GetBytes(gen, "prompt").String())
	}
	if gjson.GetBytes(gen, "response_format").String() != "url" {
		t.Fatalf("generate response_format = %s", gjson.GetBytes(gen, "response_format").String())
	}
	if gjson.GetBytes(gen, "images").Exists() {
		t.Fatalf("generate should not include images")
	}

	// edit
	edit := buildChatImagesBridgeImageRequest(chatImagesBridgeRequest{
		Model:  "gpt-image-2",
		Prompt: "edit me",
		Images: []string{"data:image/png;base64,AAA", "https://example.com/b.png"},
		Size:   "1024x1024",
	})
	if gjson.GetBytes(edit, "image").String() != "data:image/png;base64,AAA" {
		t.Fatalf("edit image = %s", gjson.GetBytes(edit, "image").String())
	}
	imgs := gjson.GetBytes(edit, "images").Array()
	if len(imgs) != 2 {
		t.Fatalf("edit images len = %d", len(imgs))
	}
	if imgs[0].Get("image_url").String() != "data:image/png;base64,AAA" {
		t.Fatalf("edit images[0].image_url = %s", imgs[0].Get("image_url").String())
	}
	if gjson.GetBytes(edit, "size").String() != "1024x1024" {
		t.Fatalf("edit size = %s", gjson.GetBytes(edit, "size").String())
	}
}

func TestWrapImagesAPIResponseAsChatCompletion(t *testing.T) {
	t.Parallel()

	imagesResp := []byte(`{
		"created": 1710000000,
		"data": [
			{"url": "data:image/png;base64,AAA"},
			{"b64_json": "BBB"}
		],
		"usage": {"total_tokens": 12, "input_tokens": 4, "output_tokens": 8}
	}`)

	out := wrapImagesAPIResponseAsChatCompletion("gpt-image-2", imagesResp)
	if gjson.GetBytes(out, "object").String() != "chat.completion" {
		t.Fatalf("object = %s", gjson.GetBytes(out, "object").String())
	}
	if gjson.GetBytes(out, "model").String() != "gpt-image-2" {
		t.Fatalf("model = %s", gjson.GetBytes(out, "model").String())
	}
	if gjson.GetBytes(out, "choices.0.message.role").String() != "assistant" {
		t.Fatalf("role = %s", gjson.GetBytes(out, "choices.0.message.role").String())
	}
	images := gjson.GetBytes(out, "choices.0.message.images").Array()
	if len(images) != 2 {
		t.Fatalf("images len = %d, body=%s", len(images), string(out))
	}
	if images[0].Get("url").String() != "data:image/png;base64,AAA" {
		t.Fatalf("images[0].url = %s", images[0].Get("url").String())
	}
	if images[1].Get("url").String() != "data:image/png;base64,BBB" {
		t.Fatalf("images[1].url = %s", images[1].Get("url").String())
	}
	content := gjson.GetBytes(out, "choices.0.message.content").String()
	if !strings.Contains(content, "data:image/png;base64,AAA") {
		t.Fatalf("content missing markdown image: %s", content)
	}
	if gjson.GetBytes(out, "usage.total_tokens").Int() != 12 {
		t.Fatalf("usage.total_tokens = %d", gjson.GetBytes(out, "usage.total_tokens").Int())
	}
}
