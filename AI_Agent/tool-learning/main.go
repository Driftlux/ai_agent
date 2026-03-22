package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

// Message 表示一条对话消息。
// 它既可以是用户消息，也可以是模型消息，还可以是工具执行后的返回消息。
// Message 统一表示对话中的一条消息。
// 同一个结构既能装用户输入，也能装模型回复，
// 还可以装工具执行完成后的回传结果。
type Message struct {
	Role       string     `json:"role"`
	Content    any        `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty"`
}

// ToolCall 表示模型请求调用某个工具。
// 模型会返回工具名和 JSON 字符串形式的参数。
// ToolCall 表示模型请求调用某个工具。
// 其中 Arguments 仍然是 JSON 字符串，
// 所以真正执行前还需要再反序列化一次。
type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// Tool 表示暴露给模型的工具定义。
// 模型会根据这里的定义决定可以调用哪些工具。
type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

// ToolFunction 描述单个工具的名称、用途和参数结构。
type ToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// ChatRequest 是发给模型接口的请求体。
type ChatRequest struct {
	Model      string    `json:"model"`
	Messages   []Message `json:"messages"`
	Tools      []Tool    `json:"tools,omitempty"`
	ToolChoice string    `json:"tool_choice,omitempty"`
}

// ChatResponse 是模型接口最小可用的响应结构。
type ChatResponse struct {
	Choices []struct {
		Message Message `json:"message"`
	} `json:"choices"`
}

// Config 表示程序运行时需要的配置。
// 这里把模型接口地址、密钥和模型名都放到配置文件中。
type Config struct {
	BaseURL string `json:"base_url"`
	APIKey  string `json:"api_key"`
	Model   string `json:"model"`
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "运行失败: %v\n", err)
		os.Exit(1)
	}
}

// run 是整个示例的入口。
// 这个版本演示“多个工具调用”的完整流程：
// 1. 把用户问题和工具定义发给模型。
// 2. 模型可能一次返回多个 tool call。
// 3. 本地依次执行这些工具。
// 4. 把每个工具结果追加回消息历史。
// 5. 再次请求模型，直到模型不再调用工具为止。
// run 演示最基础的 tool calling 闭环：
// 先向模型发请求，再根据模型是否返回 tool_calls
// 决定是结束，还是先执行本地工具后继续下一轮。
func run() error {
	configPath, err := findConfigPath()
	if err != nil {
		return err
	}

	cfg, err := loadConfig(configPath)
	if err != nil {
		return err
	}

	client := &http.Client{Timeout: 2 * time.Minute}
	ctx := context.Background()

	messages := []Message{
		{
			Role: "system",
			Content: "你是一个助手。需要查询天气、时间或计算结果时，优先调用工具，" +
				"不要自己编造。可以在同一轮里调用多个工具。",
		},
		{
			Role:    "user",
			Content: "请告诉我北京天气、当前北京时间，再计算 25 + 17，最后整理成一句话。",
		},
	}

	// 这里用循环是为了演示真正的 agent 行为。
	// 如果模型这一轮还想继续调工具，就继续执行工具并回传结果；
	// 只有当模型不再返回 tool_calls 时，才说明它要给最终答案了。
	// 最大轮数限制可以避免模型持续请求工具导致死循环。
	for round := 1; round <= 5; round++ {
		reply, err := callModel(ctx, client, cfg, ChatRequest{
			Model:      cfg.Model,
			Messages:   messages,
			Tools:      buildTools(),
			ToolChoice: "auto",
		})
		if err != nil {
			return err
		}

		fmt.Printf("\n第 %d 轮模型回复：\n", round)
		printMessage(reply)

		messages = append(messages, reply)

		if len(reply.ToolCalls) == 0 {
			return nil
		}

		// 模型可能一次返回多个工具调用。
		// 这里会按顺序逐个执行，并把每个工具结果作为 tool 消息回传。
		// 一次回复里可能包含多个工具调用，这里顺序执行并逐个回传。
		for _, call := range reply.ToolCalls {
			result := handleToolCall(call)

			fmt.Println("\n工具执行结果：")
			fmt.Println(result)

			messages = append(messages, Message{
				Role:       "tool",
				ToolCallID: call.ID,
				Name:       call.Function.Name,
				Content:    result,
			})
		}
	}

	return fmt.Errorf("超过最大轮数，模型仍未结束")
}

// buildTools 返回要暴露给模型的多个工具定义。
// 这里放了 3 个工具，分别演示查询类工具和计算类工具。
// buildTools 返回给模型的是“工具说明书”：
// 名称、用途说明和参数 schema。
// 模型只根据这些描述来决定要不要调工具。
func buildTools() []Tool {
	return []Tool{
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "get_weather",
				Description: "查询某个城市的天气",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"city": map[string]any{
							"type":        "string",
							"description": "城市名称，例如北京、上海",
						},
					},
					"required": []string{"city"},
				},
			},
		},
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "get_time",
				Description: "查询当前时间",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"timezone": map[string]any{
							"type":        "string",
							"description": "时区名称，例如 Asia/Shanghai",
						},
					},
					"required": []string{"timezone"},
				},
			},
		},
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "add_numbers",
				Description: "计算两个数字的和",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"a": map[string]any{
							"type":        "number",
							"description": "第一个数字",
						},
						"b": map[string]any{
							"type":        "number",
							"description": "第二个数字",
						},
					},
					"required": []string{"a", "b"},
				},
			},
		},
	}
}

// callModel 负责调用一次模型接口。
// 输入是消息历史和工具定义，输出是模型这一轮回复。
// callModel 负责发起一次 OpenAI 兼容接口请求。
// 这个 demo 只取第一条 choice，用最小代码展示完整链路。
func callModel(
	ctx context.Context,
	client *http.Client,
	cfg Config,
	reqBody ChatRequest,
) (Message, error) {
	data, err := json.Marshal(reqBody)
	if err != nil {
		return Message{}, err
	}

	req, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		cfg.BaseURL+"/chat/completions",
		bytes.NewReader(data),
	)
	if err != nil {
		return Message{}, err
	}
	req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return Message{}, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return Message{}, err
	}
	if resp.StatusCode >= 400 {
		return Message{}, fmt.Errorf("接口调用失败: %s: %s", resp.Status, string(body))
	}

	var result ChatResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return Message{}, err
	}
	if len(result.Choices) == 0 {
		return Message{}, fmt.Errorf("模型没有返回 choices")
	}

	return result.Choices[0].Message, nil
}

// loadConfig 负责从配置文件读取程序运行参数。
// 这样示例里就不需要再硬编码接口地址、密钥和模型名。
// loadConfig 从共享配置文件读取 base_url、api_key 和 model。
func loadConfig(path string) (Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("读取配置文件失败: %w", err)
	}

	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, fmt.Errorf("解析配置文件失败: %w", err)
	}
	if cfg.BaseURL == "" || cfg.APIKey == "" || cfg.Model == "" {
		return Config{}, fmt.Errorf("配置文件缺少 base_url、api_key 或 model")
	}

	return cfg, nil
}

func findConfigPath() (string, error) {
	candidates := []string{
		"config.json",
		filepath.Join("..", "config.json"),
	}

	if exePath, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exePath)
		candidates = append(candidates,
			filepath.Join(exeDir, "config.json"),
			filepath.Join(exeDir, "..", "config.json"),
		)
	}

	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			absPath, absErr := filepath.Abs(candidate)
			if absErr != nil {
				return "", absErr
			}
			return absPath, nil
		}
	}

	return "", fmt.Errorf("找不到 config.json，请确认它位于项目根目录")
}

// handleToolCall 根据工具名把请求分发到不同的本地函数。
// 这里相当于“模型世界”和“本地代码世界”之间的连接层。
// handleToolCall 是模型和本地代码之间的分发层。
// 模型只会返回工具名和参数，
// 真正执行哪段 Go 逻辑由这里决定。
func handleToolCall(call ToolCall) string {
	switch call.Function.Name {
	case "get_weather":
		var args struct {
			City string `json:"city"`
		}
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "get_weather 参数解析失败: " + err.Error()
		}
		return getWeather(args.City)

	case "get_time":
		var args struct {
			Timezone string `json:"timezone"`
		}
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "get_time 参数解析失败: " + err.Error()
		}
		return getTime(args.Timezone)

	case "add_numbers":
		var args struct {
			A float64 `json:"a"`
			B float64 `json:"b"`
		}
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "add_numbers 参数解析失败: " + err.Error()
		}
		return addNumbers(args.A, args.B)

	default:
		return "未知工具: " + call.Function.Name
	}
}

// getWeather 模拟天气工具。
// 这里为了教学简单，直接返回固定内容，不接真实天气接口。
func getWeather(city string) string {
	if city == "" {
		return "天气查询失败：城市不能为空"
	}
	return fmt.Sprintf("%s天气：晴天，25摄氏度。", city)
}

// getTime 模拟时间工具。
// 它根据传入时区返回当前时间。
func getTime(timezone string) string {
	if timezone == "" {
		return "时间查询失败：timezone 不能为空"
	}

	loc, err := time.LoadLocation(timezone)
	if err != nil {
		return "时间查询失败：" + err.Error()
	}

	return "当前时间：" + time.Now().In(loc).Format("2006-01-02 15:04:05")
}

// addNumbers 模拟一个计算工具。
// 它接收两个数字并返回它们的和。
func addNumbers(a, b float64) string {
	return fmt.Sprintf("计算结果：%.0f + %.0f = %.0f", a, b, a+b)
}

// printMessage 负责把模型回复打印出来。
// 如果这轮回复里包含 tool_calls，就打印每个工具调用；
// 如果没有 tool_calls，就说明模型在输出普通文本答案。
// printMessage 用于观察每一轮模型到底是在“回答”，
// 还是在“请求程序调用工具”。
func printMessage(msg Message) {
	if len(msg.ToolCalls) > 0 {
		fmt.Println("模型请求调用工具：")
		for _, call := range msg.ToolCalls {
			fmt.Printf("- 工具名: %s\n", call.Function.Name)
			fmt.Printf("- 参数: %s\n", call.Function.Arguments)
		}
		return
	}

	switch content := msg.Content.(type) {
	case string:
		fmt.Println(content)
	default:
		data, _ := json.MarshalIndent(content, "", "  ")
		fmt.Println(string(data))
	}
}
