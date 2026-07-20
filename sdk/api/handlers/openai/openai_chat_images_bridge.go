package openai

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	internalconfig "github.com/router-for-me/CLIProxyAPI/v7/internal/config"
	"github.com/router-for-me/CLIProxyAPI/v7/internal/interfaces"
	"github.com/router-for-me/CLIProxyAPI/v7/sdk/api/handlers"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// chatImagesBridgeRequest is the normalized form of a multimodal chat request
// that should be executed via the OpenAI images pipeline.
type chatImagesBridgeRequest struct {
	Model          string
	Prompt         string
	Images         []string
	Size           string
	Quality        string
	Background     string
	OutputFormat   string
	ResponseFormat string
	N              int64
}

// shouldBridgeChatToImages reports whether /v1/chat/completions should be
// redirected to the images generate/edit pipeline for the requested model.
func shouldBridgeChatToImages(rawJSON []byte) bool {
	model := strings.TrimSpace(gjson.GetBytes(rawJSON, "model").String())
	if model == "" {
		return false
	}
	return isSupportedImagesModel(model)
}

func extractChatImagesBridgeRequest(rawJSON []byte) (chatImagesBridgeRequest, error) {
	out := chatImagesBridgeRequest{
		Model:          strings.TrimSpace(gjson.GetBytes(rawJSON, "model").String()),
		Size:           strings.TrimSpace(gjson.GetBytes(rawJSON, "size").String()),
		Quality:        strings.TrimSpace(gjson.GetBytes(rawJSON, "quality").String()),
		Background:     strings.TrimSpace(gjson.GetBytes(rawJSON, "background").String()),
		OutputFormat:   strings.TrimSpace(gjson.GetBytes(rawJSON, "output_format").String()),
		ResponseFormat: strings.TrimSpace(gjson.GetBytes(rawJSON, "response_format").String()),
	}
	if out.Model == "" {
		return out, fmt.Errorf("model is required")
	}
	if n := gjson.GetBytes(rawJSON, "n"); n.Exists() && n.Type == gjson.Number {
		out.N = n.Int()
	}

	var promptParts []string
	var images []string
	seenImage := make(map[string]struct{})

	appendImage := func(url string) {
		url = strings.TrimSpace(url)
		if url == "" {
			return
		}
		if _, ok := seenImage[url]; ok {
			return
		}
		seenImage[url] = struct{}{}
		images = append(images, url)
	}

	extractFromContent := func(content gjson.Result) {
		if !content.Exists() {
			return
		}
		if content.Type == gjson.String {
			if text := strings.TrimSpace(content.String()); text != "" {
				promptParts = append(promptParts, text)
			}
			return
		}
		if !content.IsArray() {
			return
		}
		for _, part := range content.Array() {
			partType := strings.ToLower(strings.TrimSpace(part.Get("type").String()))
			switch partType {
			case "text", "input_text":
				if text := strings.TrimSpace(part.Get("text").String()); text != "" {
					promptParts = append(promptParts, text)
				}
			case "image_url", "input_image", "image":
				url := strings.TrimSpace(part.Get("image_url.url").String())
				if url == "" {
					if imageURL := part.Get("image_url"); imageURL.Type == gjson.String {
						url = strings.TrimSpace(imageURL.String())
					}
				}
				if url == "" {
					url = strings.TrimSpace(part.Get("url").String())
				}
				if url == "" {
					url = strings.TrimSpace(part.Get("image").String())
				}
				appendImage(url)
			default:
				// Some gateways omit type and only send image_url / text fields.
				if text := strings.TrimSpace(part.Get("text").String()); text != "" && !part.Get("image_url").Exists() {
					promptParts = append(promptParts, text)
				}
				url := strings.TrimSpace(part.Get("image_url.url").String())
				if url == "" {
					if imageURL := part.Get("image_url"); imageURL.Type == gjson.String {
						url = strings.TrimSpace(imageURL.String())
					}
				}
				if url == "" {
					url = strings.TrimSpace(part.Get("url").String())
				}
				appendImage(url)
			}
		}
	}

	messages := gjson.GetBytes(rawJSON, "messages")
	if messages.IsArray() {
		for _, msg := range messages.Array() {
			extractFromContent(msg.Get("content"))
		}
	}

	// Fallbacks for non-standard payloads that still hit chat/completions.
	if len(promptParts) == 0 {
		if p := strings.TrimSpace(gjson.GetBytes(rawJSON, "prompt").String()); p != "" {
			promptParts = append(promptParts, p)
		}
	}
	if len(images) == 0 {
		for _, url := range collectXAIImagesFromJSON(rawJSON) {
			appendImage(url)
		}
	}

	out.Prompt = strings.TrimSpace(strings.Join(promptParts, "\n"))
	out.Images = images
	if out.Prompt == "" {
		return out, fmt.Errorf("prompt is required (provide text content in messages)")
	}
	return out, nil
}

func buildChatImagesBridgeImageRequest(req chatImagesBridgeRequest) []byte {
	payload := []byte(`{}`)
	payload, _ = sjson.SetBytes(payload, "model", req.Model)
	payload, _ = sjson.SetBytes(payload, "prompt", req.Prompt)

	// Prefer URL so Nomi can read choices[].message.images[].url directly
	// (data:image/...;base64,... is accepted by its extractChatImageUrl fallback too).
	responseFormat := normalizeImagesResponseFormat(req.ResponseFormat)
	if req.ResponseFormat == "" {
		responseFormat = "url"
	}
	payload, _ = sjson.SetBytes(payload, "response_format", responseFormat)

	if req.Size != "" {
		payload, _ = sjson.SetBytes(payload, "size", req.Size)
	}
	if req.Quality != "" {
		payload, _ = sjson.SetBytes(payload, "quality", req.Quality)
	}
	if req.Background != "" {
		payload, _ = sjson.SetBytes(payload, "background", req.Background)
	}
	if req.OutputFormat != "" {
		payload, _ = sjson.SetBytes(payload, "output_format", req.OutputFormat)
	}
	if req.N > 0 {
		payload, _ = sjson.SetBytes(payload, "n", req.N)
	}

	if len(req.Images) > 0 {
		// Primary image field used by some OpenAI-compatible edit gateways.
		payload, _ = sjson.SetBytes(payload, "image", req.Images[0])
		// Codex openai-image edit path expects images[].image_url as a string.
		for _, url := range req.Images {
			item := []byte(`{}`)
			item, _ = sjson.SetBytes(item, "image_url", url)
			payload, _ = sjson.SetRawBytes(payload, "images.-1", item)
		}
	}
	return payload
}

func wrapImagesAPIResponseAsChatCompletion(model string, imagesResp []byte) []byte {
	created := gjson.GetBytes(imagesResp, "created").Int()
	if created == 0 {
		created = time.Now().Unix()
	}

	out := []byte(`{"id":"","object":"chat.completion","created":0,"model":"","choices":[{"index":0,"message":{"role":"assistant","content":"","images":[]},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}`)
	out, _ = sjson.SetBytes(out, "id", fmt.Sprintf("chatcmpl-img-%d", created))
	out, _ = sjson.SetBytes(out, "created", created)
	out, _ = sjson.SetBytes(out, "model", model)

	var markdownParts []string
	data := gjson.GetBytes(imagesResp, "data")
	if data.IsArray() {
		for _, item := range data.Array() {
			url := strings.TrimSpace(item.Get("url").String())
			if url == "" {
				if b64 := strings.TrimSpace(item.Get("b64_json").String()); b64 != "" {
					url = "data:image/png;base64," + b64
				}
			}
			if url == "" {
				continue
			}
			img := []byte(`{}`)
			img, _ = sjson.SetBytes(img, "url", url)
			// OpenAI-style multimodal content parts some clients also accept.
			img, _ = sjson.SetBytes(img, "type", "image_url")
			img, _ = sjson.SetBytes(img, "image_url.url", url)
			out, _ = sjson.SetRawBytes(out, "choices.0.message.images.-1", img)
			markdownParts = append(markdownParts, fmt.Sprintf("![image](%s)", url))
		}
	}

	content := strings.Join(markdownParts, "\n")
	if content == "" {
		content = "Image generation completed."
	}
	out, _ = sjson.SetBytes(out, "choices.0.message.content", content)

	if usage := gjson.GetBytes(imagesResp, "usage"); usage.Exists() && usage.Type == gjson.JSON {
		out, _ = sjson.SetRawBytes(out, "usage", []byte(usage.Raw))
	}
	return out
}

// handleChatImagesBridge translates a multimodal chat/completions request into
// an images generate/edit call and wraps the result as a chat.completion response
// that Nomi (and similar clients) can parse via message.images[0].url.
func (h *OpenAIAPIHandler) handleChatImagesBridge(c *gin.Context, rawJSON []byte) {
	if h != nil && h.BaseAPIHandler != nil && h.BaseAPIHandler.Cfg != nil && h.BaseAPIHandler.Cfg.DisableImageGeneration == internalconfig.DisableImageGenerationAll {
		c.AbortWithStatus(http.StatusNotFound)
		return
	}

	req, err := extractChatImagesBridgeRequest(rawJSON)
	if err != nil {
		c.JSON(http.StatusBadRequest, handlers.ErrorResponse{
			Error: handlers.ErrorDetail{
				Message: fmt.Sprintf("Invalid request: %v", err),
				Type:    "invalid_request_error",
			},
		})
		return
	}
	if rejectUnsupportedImagesModel(c, req.Model) {
		return
	}

	imageReq := buildChatImagesBridgeImageRequest(req)
	path := imagesGenerationsPath
	if len(req.Images) > 0 {
		path = imagesEditsPath
	}

	// Force images-executor routing even though the HTTP route is chat/completions.
	c.Set(handlers.RequestPathOverrideGinKey, path)
	defer c.Set(handlers.RequestPathOverrideGinKey, nil)

	cliCtx, cliCancel := h.GetContextWithCancel(h, c, context.Background())
	cliCtx = handlers.WithDisallowFreeAuth(cliCtx)
	stopKeepAlive := h.StartNonStreamingKeepAlive(c, cliCtx)

	var (
		resp            []byte
		upstreamHeaders http.Header
		errMsg          *interfaces.ErrorMessage
	)

	switch {
	case isCodexImagesToolModel(req.Model):
		resp, upstreamHeaders, errMsg = h.ExecuteImageWithAuthManager(cliCtx, xaiImagesHandlerType, req.Model, imageReq, "")
	case isXAIImagesModel(req.Model):
		responseFormat := normalizeImagesResponseFormat(gjson.GetBytes(imageReq, "response_format").String())
		if len(req.Images) == 0 {
			xaiReq := buildXAIImagesGenerationsRequest(imageReq, req.Model, responseFormat)
			resp, upstreamHeaders, errMsg = h.ExecuteImageWithAuthManager(cliCtx, xaiImagesHandlerType, req.Model, xaiReq, "")
		} else {
			aspectRatio, resolution, n := xaiImagesEditOptionsFromJSON(imageReq)
			xaiReq := buildXAIImagesEditRequest(req.Model, req.Prompt, req.Images, responseFormat, aspectRatio, resolution, n)
			resp, upstreamHeaders, errMsg = h.ExecuteImageWithAuthManager(cliCtx, xaiImagesHandlerType, req.Model, xaiReq, "")
		}
	case isOpenAICompatImagesModel(req.Model):
		resp, upstreamHeaders, errMsg = h.ExecuteImageWithAuthManager(cliCtx, xaiImagesHandlerType, req.Model, imageReq, "")
	default:
		stopKeepAlive()
		cliCancel(nil)
		c.JSON(http.StatusBadRequest, handlers.ErrorResponse{
			Error: handlers.ErrorDetail{
				Message: fmt.Sprintf("Model %s is not supported for chat image bridge", req.Model),
				Type:    "invalid_request_error",
			},
		})
		return
	}

	stopKeepAlive()
	if errMsg != nil {
		h.WriteErrorResponse(c, errMsg)
		if errMsg.Error != nil {
			cliCancel(errMsg.Error)
		} else {
			cliCancel(nil)
		}
		return
	}

	// XAI executor may return raw xAI payload; normalize when needed.
	if isXAIImagesModel(req.Model) {
		responseFormat := normalizeImagesResponseFormat(gjson.GetBytes(imageReq, "response_format").String())
		if !gjson.GetBytes(resp, "data").Exists() {
			if converted, errConvert := buildImagesAPIResponseFromXAI(resp, responseFormat); errConvert == nil {
				resp = converted
			}
		}
	}

	chatResp := wrapImagesAPIResponseAsChatCompletion(req.Model, resp)
	handlers.WriteUpstreamHeaders(c.Writer.Header(), upstreamHeaders)
	c.Header("Content-Type", "application/json")
	_, _ = c.Writer.Write(chatResp)
	cliCancel(nil)
}
