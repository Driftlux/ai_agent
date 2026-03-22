package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"golang.org/x/text/encoding/simplifiedchinese"
	"golang.org/x/text/transform"
)

// Message 是对话历史里的统一消息结构。
// 这样每一轮都可以把用户消息、模型消息、工具消息
// 一起重新发给模型，形成完整上下文。
type Message struct {
	Role       string     `json:"role"`
	Content    any        `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty"`
}

// ToolCall 表示模型想调用某个工具。
// Arguments 仍然是字符串形式的 JSON，
// 所以后面需要先解析再执行。
type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type ChatRequest struct {
	Model      string    `json:"model"`
	Messages   []Message `json:"messages"`
	Tools      []Tool    `json:"tools,omitempty"`
	ToolChoice string    `json:"tool_choice,omitempty"`
}

type ChatResponse struct {
	Choices []struct {
		Message Message `json:"message"`
	} `json:"choices"`
}

type Config struct {
	BaseURL string `json:"base_url"`
	APIKey  string `json:"api_key"`
	Model   string `json:"model"`
}

type Agent struct {
	cfg           Config
	client        *http.Client
	workspaceRoot string
}

func main() {
	// 如果 run 返回错误，说明初始化、请求模型或执行工具的某一步失败了。
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "运行失败: %v\n", err)
		os.Exit(1)
	}
}

// run 负责初始化 agent，并给出一个默认学习用 query。
// 如果命令行传入了参数，就改用用户自定义 query。
func run() error {
	configPath, err := findConfigPath()
	// 只要找不到配置文件，就没法继续请求模型接口。
	if err != nil {
		return err
	}

	cfg, err := loadConfig(configPath)
	// 配置读取失败就没法继续发模型请求，所以直接返回。
	if err != nil {
		return err
	}

	workspaceRoot, err := filepath.Abs(".")
	// 如果当前目录都解析不出来，后续文件工具和命令工具都会失效。
	if err != nil {
		return fmt.Errorf("解析工作目录失败: %w", err)
	}

	agent := Agent{
		cfg:           cfg,
		client:        &http.Client{Timeout: 2 * time.Minute},
		workspaceRoot: workspaceRoot,
	}

	query := `写一个 todo list 网页，要求 1. 页面里有输入框和提交按钮，可以添加待办事项；使用vite+react+typescript；2. 待办事项可以删除和标记完成；使用yarn作为包管理工具`
	// 命令行传参时，优先使用用户提供的问题，方便你自行测试不同任务。
	if len(os.Args) > 1 {
		query = strings.Join(os.Args[1:], " ")
	}

	result, err := agent.RunAgent(context.Background(), query, 20)
	// agent 主循环里的任意一步出错，都向上返回。
	if err != nil {
		return err
	}

	fmt.Println("\n最终回复:")
	fmt.Println(result)
	return nil
}

// RunAgent 是这个 demo 的主循环。
// 模型负责决策是否调用工具，
// 本地代码负责真正执行工具并把结果回传。
func (a Agent) RunAgent(ctx context.Context, query string, maxIterations int) (string, error) {
	messages := []Message{
		{
			Role: "system",
			Content: "你是一个项目助手，要优先使用工具完成任务。\n\n" +
				"当前工作目录: " + a.workspaceRoot + "\n\n" +
				"可用工具：\n" +
				"1. read_file: 读取文件\n" +
				"2. write_file: 写文件\n" +
				"3. list_directory: 列目录\n" +
				"4. execute_command: 执行命令\n\n" +
				"重要规则：\n" +
				"- 当用户要求看文件、看目录、执行命令时，优先调用工具，不要假设结果。\n" +
				"- execute_command 支持 working_directory 参数；如果已经传了 working_directory，就不要在 command 里再写 cd。\n" +
				"- 回复保持简洁，重点说明做了什么。" +
				"- 使用yarn安装依赖，构建命令是 yarn build，开发命令是 yarn dev。",
		},
		{Role: "user", Content: query},
	}

	// 这里用 for 控制最多执行多少轮，避免模型反复请求工具造成无限循环。
	for i := 1; i <= maxIterations; i++ {
		reply, err := a.callModel(ctx, ChatRequest{
			Model:      a.cfg.Model,
			Messages:   messages,
			Tools:      buildTools(),
			ToolChoice: "auto",
		})
		// 某一轮请求模型失败，就终止整个 agent 流程。
		if err != nil {
			return "", err
		}

		fmt.Printf("\n第 %d 轮模型回复:\n", i)
		printMessage(reply)
		messages = append(messages, reply)

		// 没有 tool_calls 说明模型这轮已经直接给出了最终答案。
		if len(reply.ToolCalls) == 0 {
			return messageText(reply.Content), nil
		}

		// 一次模型回复里可能有多个工具调用。
		// 所以这里继续遍历，把每一个工具调用都执行并回填到上下文里。
		for _, toolCall := range reply.ToolCalls {
			result := a.handleToolCall(ctx, toolCall)
			fmt.Printf("\n工具结果 [%s]:\n%s\n", toolCall.Function.Name, result)

			messages = append(messages, Message{
				Role:       "tool",
				ToolCallID: toolCall.ID,
				Name:       toolCall.Function.Name,
				Content:    result,
			})
		}
	}

	return "", fmt.Errorf("超过最大轮数 %d，模型仍未结束", maxIterations)
}

// buildTools 定义提供给模型的工具 schema。
// 模型看不到 Go 函数本身，只能看到这里的描述。
func buildTools() []Tool {
	return []Tool{
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "read_file",
				Description: "读取指定文件内容，适合查看代码、配置和文档。",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"file_path": map[string]any{
							"type":        "string",
							"description": "要读取的文件路径，可以是相对路径或绝对路径。",
						},
					},
					"required": []string{"file_path"},
				},
			},
		},
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "write_file",
				Description: "写入文件内容，会自动创建缺失的目录。",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"file_path": map[string]any{
							"type":        "string",
							"description": "要写入的文件路径。",
						},
						"content": map[string]any{
							"type":        "string",
							"description": "文件内容。",
						},
					},
					"required": []string{"file_path", "content"},
				},
			},
		},
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "list_directory",
				Description: "列出指定目录下的文件和子目录。",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"directory_path": map[string]any{
							"type":        "string",
							"description": "目录路径。",
						},
					},
					"required": []string{"directory_path"},
				},
			},
		},
		{
			Type: "function",
			Function: ToolFunction{
				Name:        "execute_command",
				Description: "执行系统命令，支持指定工作目录，适合构建、测试和查看命令输出。",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{
							"type":        "string",
							"description": "要执行的命令。",
						},
						"working_directory": map[string]any{
							"type":        "string",
							"description": "命令执行目录。提供后，不要在 command 里再次使用 cd。",
						},
					},
					"required": []string{"command"},
				},
			},
		},
	}
}

// callModel 把消息历史和工具定义一起发给模型，
// 让模型决定下一步是直接回答还是继续调工具。
func (a Agent) callModel(ctx context.Context, reqBody ChatRequest) (Message, error) {
	data, err := json.Marshal(reqBody)
	// 请求体编码失败，说明本地要发送的数据结构就有问题。
	if err != nil {
		return Message{}, err
	}

	req, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		a.cfg.BaseURL+"/chat/completions",
		bytes.NewReader(data),
	)
	// 请求对象构造失败时，HTTP 调用无法开始。
	if err != nil {
		return Message{}, err
	}
	req.Header.Set("Authorization", "Bearer "+a.cfg.APIKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := a.client.Do(req)
	// 网络失败、超时等问题会在这里暴露出来。
	if err != nil {
		return Message{}, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	// 这里先把响应体完整读出来，后面无论成功还是失败都能统一处理。
	if err != nil {
		return Message{}, err
	}
	// 只要 HTTP 状态码已经是错误，就直接把服务端返回内容带出来。
	if resp.StatusCode >= 400 {
		return Message{}, fmt.Errorf("接口调用失败: %s: %s", resp.Status, string(body))
	}

	// 为了简化 demo，这里只取第一条候选回复。
	var result ChatResponse
	// 只有成功解析出 JSON，后面才能拿到 choices 和 message。
	if err := json.Unmarshal(body, &result); err != nil {
		return Message{}, err
	}
	// 空 choices 说明模型接口返回格式不符合预期。
	if len(result.Choices) == 0 {
		return Message{}, errors.New("模型没有返回 choices")
	}

	return result.Choices[0].Message, nil
}

// loadConfig 读取共享的根目录配置文件。
func loadConfig(path string) (Config, error) {
	data, err := os.ReadFile(path)
	// 配置文件不存在或读不到时，直接返回。
	if err != nil {
		return Config{}, fmt.Errorf("读取配置文件失败: %w", err)
	}

	var cfg Config
	// 如果 config.json 不是合法 JSON，这里会失败。
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, fmt.Errorf("解析配置文件失败: %w", err)
	}
	// 三个核心字段缺一不可，否则无法调用兼容接口。
	if cfg.BaseURL == "" || cfg.APIKey == "" || cfg.Model == "" {
		return Config{}, errors.New("配置文件缺少 base_url、api_key 或 model")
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

	// 依次尝试多个候选位置，兼容从根目录运行和从子目录运行两种方式。
	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			absPath, absErr := filepath.Abs(candidate)
			if absErr != nil {
				return "", absErr
			}
			return absPath, nil
		}
	}

	return "", errors.New("找不到 config.json，请确认它位于项目根目录")
}

// handleToolCall 是工具调度中心，
// 负责把模型给出的工具名映射到真实的本地实现。
func (a Agent) handleToolCall(ctx context.Context, call ToolCall) string {
	// switch 比一串 if 更直观，适合做“按工具名分发”。
	switch call.Function.Name {
	case "read_file":
		var args struct {
			FilePath string `json:"file_path"`
		}
		// 先把 arguments JSON 解析出来，再交给真正的读文件函数。
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "read_file 参数解析失败: " + err.Error()
		}
		return a.readFile(args.FilePath)

	case "write_file":
		var args struct {
			FilePath string `json:"file_path"`
			Content  string `json:"content"`
		}
		// 只要参数解析失败，就不能继续写文件。
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "write_file 参数解析失败: " + err.Error()
		}
		return a.writeFile(args.FilePath, args.Content)

	case "list_directory":
		var args struct {
			DirectoryPath string `json:"directory_path"`
		}
		// list_directory 只有把目录参数解析成功，才能真正读取目录内容。
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "list_directory 参数解析失败: " + err.Error()
		}
		return a.listDirectory(args.DirectoryPath)

	case "execute_command":
		var args struct {
			Command          string `json:"command"`
			WorkingDirectory string `json:"working_directory"`
		}
		// execute_command 的参数最复杂，所以也先在这里做统一解析。
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "execute_command 参数解析失败: " + err.Error()
		}
		return a.executeCommand(ctx, args.Command, args.WorkingDirectory)

	default:
		// 模型如果返回了未注册工具，就明确告诉它本地不认识这个名字。
		return "未知工具: " + call.Function.Name
	}
}

// readFile 在真正读取前会先做路径校验，
// 防止模型访问工作区以外的文件。
func (a Agent) readFile(path string) string {
	resolved, err := a.resolvePath(path)
	// 路径非法时，后续读取没有意义，直接返回错误文本。
	if err != nil {
		return "读取文件失败: " + err.Error()
	}

	data, err := os.ReadFile(resolved)
	// 真正文件不存在、没权限等错误会在这里出现。
	if err != nil {
		return "读取文件失败: " + err.Error()
	}

	return fmt.Sprintf("文件内容 (%s):\n%s", resolved, string(data))
}

// writeFile 会自动创建目录，方便模型直接生成新文件。
func (a Agent) writeFile(path string, content string) string {
	resolved, err := a.resolvePath(path)
	// 如果目标路径本身不合法，就不要继续创建目录或写文件。
	if err != nil {
		return "写入文件失败: " + err.Error()
	}

	// 先确保父目录存在，这样下面的 WriteFile 才不会因为目录缺失失败。
	if err := os.MkdirAll(filepath.Dir(resolved), 0o755); err != nil {
		return "写入文件失败: " + err.Error()
	}
	// 目录准备好之后，才真正写入文件内容。
	if err := os.WriteFile(resolved, []byte(content), 0o644); err != nil {
		return "写入文件失败: " + err.Error()
	}

	return "文件写入成功: " + resolved
}

// listDirectory 用来帮助模型快速了解当前项目结构。
func (a Agent) listDirectory(path string) string {
	// 没传路径时默认列当前工作区，便于快速让模型了解项目结构。
	if strings.TrimSpace(path) == "" {
		path = "."
	}

	resolved, err := a.resolvePath(path)
	// 路径不合法时，目录读取也必须立即停止。
	if err != nil {
		return "列目录失败: " + err.Error()
	}

	entries, err := os.ReadDir(resolved)
	// 目录不存在或不可读时会在这里返回错误。
	if err != nil {
		return "列目录失败: " + err.Error()
	}

	lines := make([]string, 0, len(entries)+1)
	lines = append(lines, "目录内容:")
	// 遍历目录项，把文件和子目录统一整理成字符串列表。
	for _, entry := range entries {
		name := entry.Name()
		// 如果是目录，补一个斜杠，方便人和模型一眼区分。
		if entry.IsDir() {
			name += "/"
		}
		lines = append(lines, "- "+name)
	}
	return strings.Join(lines, "\n")
}

// executeCommand 是最接近“agent 动手做事”的工具。
// 它会切换工作目录、执行命令，并把输出收集回来。
func (a Agent) executeCommand(ctx context.Context, command string, workingDirectory string) string {
	// 空命令没有执行价值，所以这里先拦掉。
	if strings.TrimSpace(command) == "" {
		return "命令执行失败: command 不能为空"
	}

	cwd := a.workspaceRoot
	// 只有用户或模型明确传了 workingDirectory，才切换执行目录。
	if strings.TrimSpace(workingDirectory) != "" {
		resolved, err := a.resolvePath(workingDirectory)
		// 工作目录非法时，不能继续执行命令。
		if err != nil {
			return "命令执行失败: " + err.Error()
		}
		cwd = resolved
	}

	cmdCtx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()

	cmd := exec.CommandContext(cmdCtx, "powershell", "-Command", command)
	cmd.Dir = cwd
	output, err := cmd.CombinedOutput()

	var builder strings.Builder
	// 有输出时先把标准输出/错误输出保存下来，便于模型后续阅读结果。
	if len(output) > 0 {
		builder.WriteString("命令输出:\n")
		decodedOutput := decodeWindowsText(output)
		builder.WriteString(decodedOutput)
		// 如果命令输出最后没有换行，这里补一个，保证拼接后的文本整洁。
		if !strings.HasSuffix(decodedOutput, "\n") {
			builder.WriteByte('\n')
		}
	}

	// 如果是上下文超时，优先返回超时信息，而不是普通执行错误。
	if cmdCtx.Err() == context.DeadlineExceeded {
		builder.WriteString("命令执行失败: 超时\n")
		return builder.String()
	}
	// 命令返回非 0、命令不存在等问题都会落到这里。
	if err != nil {
		builder.WriteString("命令执行失败: ")
		builder.WriteString(err.Error())
		return builder.String()
	}

	builder.WriteString("命令执行成功")
	// 如果确实切过目录，就把实际执行目录带回去，方便模型继续后续操作。
	if workingDirectory != "" {
		builder.WriteString("，工作目录: ")
		builder.WriteString(cwd)
	}
	return builder.String()
}

// resolvePath 会把路径转成绝对路径，再校验它是否还在工作区内。
// 这是文件读写和命令执行前的基础安全边界。
func (a Agent) resolvePath(path string) (string, error) {
	// 空路径通常意味着模型漏参了，这里直接拦下。
	if strings.TrimSpace(path) == "" {
		return "", errors.New("路径不能为空")
	}

	cleaned := path
	// 相对路径统一拼到工作区根目录下，便于后续做边界校验。
	if !filepath.IsAbs(cleaned) {
		cleaned = filepath.Join(a.workspaceRoot, cleaned)
	}

	resolved, err := filepath.Abs(cleaned)
	// 如果连绝对路径都解析不出来，说明这个路径不能安全使用。
	if err != nil {
		return "", fmt.Errorf("解析路径失败: %w", err)
	}

	relative, err := filepath.Rel(a.workspaceRoot, resolved)
	// Rel 失败时就没法判断是否越界，因此也要立即返回。
	if err != nil {
		return "", fmt.Errorf("校验路径失败: %w", err)
	}
	// 一旦路径跳出了工作区，就拒绝执行，防止越权访问。
	if relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("路径超出工作区: %s", path)
	}

	return resolved, nil
}

// printMessage 用来区分当前这轮是最终回答，
// 还是模型又请求了一次工具调用。
func printMessage(msg Message) {
	// 只要存在 tool_calls，就优先把每个工具请求打印出来。
	if len(msg.ToolCalls) > 0 {
		fmt.Println("模型请求调用工具:")
		// 遍历每个工具调用，方便你观察模型到底想调什么。
		for _, call := range msg.ToolCalls {
			fmt.Printf("- 工具名: %s\n", call.Function.Name)
			fmt.Printf("- 参数: %s\n", call.Function.Arguments)
		}
		return
	}

	fmt.Println(messageText(msg.Content))
}

func messageText(content any) string {
	// switch 让我们根据 content 的真实类型选择不同打印方式。
	switch v := content.(type) {
	case string:
		// 普通字符串直接返回即可。
		return v
	default:
		// 不是字符串时，统一转成漂亮的 JSON 方便查看。
		data, _ := json.MarshalIndent(v, "", "  ")
		return string(data)
	}
}

func decodeWindowsText(data []byte) string {
	if len(data) == 0 {
		return ""
	}

	// 先尝试按 UTF-8 直接使用；如果不是合法 UTF-8，再回退到 GBK。
	if utf8Text := string(data); utf8.ValidString(utf8Text) {
		return utf8Text
	}

	reader := transform.NewReader(bytes.NewReader(data), simplifiedchinese.GBK.NewDecoder())
	decoded, err := io.ReadAll(reader)
	if err == nil && utf8.Valid(decoded) {
		return string(decoded)
	}

	return string(data)
}
