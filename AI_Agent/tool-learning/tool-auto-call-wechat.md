# 让大模型真正动手做事：一文讲透 Tool Calling

很多人第一次用大模型，都会有一种感觉：

它很会回答问题，但不会真的去做事。

你问它“帮我查天气”“帮我读文件”“帮我算结果”，如果没有额外能力，它通常只能告诉你“应该怎么做”，而不是直接帮你完成。

这时候，就需要用到 `Tool`。

一句话理解：

**Tool Calling 的本质，就是让模型负责“决定做什么”，让程序负责“真正去做”。**

这篇文章会用一个 OpenAI 兼容接口的例子，讲清楚三件事：

1. Tool Calling 是怎么工作的
2. 服务端为什么要二次请求模型
3. 用 Go 怎么实现一个最小闭环

## 一、Tool 到底解决了什么问题？

普通对话模式下，大模型的流程很简单：

1. 你提问
2. 模型理解问题
3. 模型返回文本答案

这个模式适合“问答”，但不适合“执行”。

因为现实任务往往需要连接外部世界，比如：

- 查询天气
- 获取时间
- 读取文件
- 调用数据库
- 调用业务接口

这些事情不是模型凭空知道的，必须通过你提供的工具来完成。

所以 Tool Calling 可以理解成一种分工：

- 模型负责判断：该调用什么工具、传什么参数
- 程序负责执行：真的去调用函数或服务
- 模型负责整合：拿到结果后生成最终答案

## 二、Tool 是怎么传给模型的？

现在很多模型平台都支持 OpenAI 兼容格式，比如：

[`https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`](https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions)

请求时，除了 `model` 和 `messages`，还可以额外传一个 `tools` 数组：

```json
{
  "model": "模型名",
  "messages": [
    {"role": "system", "content": "系统提示词"},
    {"role": "user", "content": "用户问题"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "工具名",
        "description": "工具说明",
        "parameters": {
          "type": "object",
          "properties": {
            "参数名": {
              "type": "string",
              "description": "参数说明"
            }
          },
          "required": ["参数名"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}
```

这里最关键的是三项：

- `name`：工具名
- `description`：工具用途
- `parameters`：参数 Schema

你传给模型的，不是函数本身，而是函数说明书。

## 三、`tool_choice` 是什么？

`tool_choice` 决定这一轮模型能不能调用工具。

最常见的三种方式：

- `auto`：模型自己判断要不要调用工具
- `none`：本轮不允许调用工具
- 指定某个工具：强制调用指定工具

一般最常用的是：

```json
"tool_choice": "auto"
```

## 四、一个最小示例

假设我们给模型提供了 3 个工具：

- `get_weather`
- `get_time`
- `add_numbers`

用户提问：

> 请告诉我北京天气、当前北京时间，再计算 25 + 17，最后整理成一句话。

这时候模型第一次返回的，通常不是最终答案，而是 `tool_calls`：

```json
{
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_1",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\":\"北京\"}"
        }
      },
      {
        "id": "call_2",
        "type": "function",
        "function": {
          "name": "get_time",
          "arguments": "{\"timezone\":\"Asia/Shanghai\"}"
        }
      },
      {
        "id": "call_3",
        "type": "function",
        "function": {
          "name": "add_numbers",
          "arguments": "{\"a\":25,\"b\":17}"
        }
      }
    ]
  }
}
```

这一步说明：

- 模型没有真正执行工具
- 模型只是告诉你要调什么、参数是什么
- 真正执行工具的仍然是你的程序

## 五、为什么服务端还要再请求模型一次？

因为模型第一次只负责“决定调用什么工具”，并没有完成最终回答。

所以你必须：

1. 执行这些工具
2. 把结果包装成 `tool` 消息
3. 再发给模型

例如：

```json
[
  {
    "role": "tool",
    "tool_call_id": "call_1",
    "name": "get_weather",
    "content": "北京天气：晴天，25摄氏度。"
  },
  {
    "role": "tool",
    "tool_call_id": "call_2",
    "name": "get_time",
    "content": "当前时间：2026-03-15 17:32:14"
  },
  {
    "role": "tool",
    "tool_call_id": "call_3",
    "name": "add_numbers",
    "content": "计算结果：25 + 17 = 42"
  }
]
```

然后模型才会基于这些结果，输出最后那句自然语言答案。

## 六、完整流程其实就是一个循环

```mermaid
flowchart TD
    A["用户提问"] --> B["请求模型"]
    B --> C{"是否返回 tool_calls"}
    C -- "否" --> D["直接输出答案"]
    C -- "是" --> E["解析工具名和参数"]
    E --> F["本地执行工具"]
    F --> G["把结果追加为 tool 消息"]
    G --> B
```

所以 Tool Calling 的核心不是“调一次工具”，而是一个闭环：

**模型决策 -> 程序执行 -> 结果回传 -> 模型继续决策**

## 七、用 Go 怎么实现这个闭环？

下面直接看最关键的几段代码。

### 1. 先定义消息结构

```go
type Message struct {
    Role       string     `json:"role"`
    Content    any        `json:"content,omitempty"`
    ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
    ToolCallID string     `json:"tool_call_id,omitempty"`
    Name       string     `json:"name,omitempty"`
}

type ToolCall struct {
    ID       string `json:"id"`
    Type     string `json:"type"`
    Function struct {
        Name      string `json:"name"`
        Arguments string `json:"arguments"`
    } `json:"function"`
}
```

这里最关键的是 `ToolCall`。

因为模型返回工具调用时，你最关心的就是两件事：

- 调哪个工具
- 参数是什么

注意一个细节：

**`arguments` 是 JSON 字符串，不是对象。**

所以后面还要再解析一次。

### 2. 用 `buildTools()` 把工具描述给模型

```go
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
                        "city": map[string]any{"type": "string"},
                    },
                    "required": []string{"city"},
                },
            },
        },
    }
}
```

真实代码里你可以继续加 `get_time`、`add_numbers` 等工具，原理完全一样。

这一层的意义是告诉模型：

- 我有哪些工具
- 每个工具是干什么的
- 每个工具需要什么参数

### 3. 核心就在 `run()` 这个循环里

```go
func run() error {
    messages := []Message{
        {Role: "system", Content: "需要查询天气、时间或计算结果时，优先调用工具。"},
        {Role: "user", Content: "请告诉我北京天气、当前北京时间，再计算 25 + 17。"},
    }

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

        messages = append(messages, reply)
        if len(reply.ToolCalls) == 0 {
            return nil
        }

        for _, call := range reply.ToolCalls {
            result := handleToolCall(call)
            messages = append(messages, Message{
                Role:       "tool",
                ToolCallID: call.ID,
                Name:       call.Function.Name,
                Content:    result,
            })
        }
    }
    return fmt.Errorf("超过最大轮数")
}
```

这段代码就是整套 Tool Calling 的核心。

它做的事情很简单：

1. 请求模型
2. 看模型有没有返回 `tool_calls`
3. 如果有，就逐个执行工具
4. 把工具结果塞回上下文
5. 继续下一轮

这里有两个细节很重要。

第一，为什么要循环？

因为模型不一定一轮就结束，可能会连续调多轮工具。

第二，为什么要限制最大轮数？

因为如果模型一直返回 `tool_calls`，程序就会死循环。

### 4. 用 `handleToolCall()` 执行本地工具

```go
func handleToolCall(call ToolCall) string {
    switch call.Function.Name {
    case "get_weather":
        var args struct {
            City string `json:"city"`
        }
        if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
            return "参数解析失败: " + err.Error()
        }
        return getWeather(args.City)
    default:
        return "未知工具: " + call.Function.Name
    }
}
```

这层就是“模型世界”和“本地代码世界”的接缝。

模型只负责告诉你：

- 工具名
- 参数字符串

至于真正调用哪个 Go 函数、怎么处理错误，全都由这层负责。

### 5. 工具本身其实就是普通函数

```go
func getWeather(city string) string {
    if city == "" {
        return "天气查询失败：城市不能为空"
    }
    return fmt.Sprintf("%s天气：晴天，25摄氏度。", city)
}

func addNumbers(a, b float64) string {
    return fmt.Sprintf("计算结果：%.0f + %.0f = %.0f", a, b, a+b)
}
```

这就是最关键的一点：

**Tool 并不神秘，它本质上就是普通函数。**

你完全可以把这里换成：

- 读文件
- 查数据库
- 调搜索接口
- 调内部服务

底层机制都一样。

## 八、如果把“天气工具”换成“读文件工具”呢？

原理完全一样。

比如你定义一个工具：

- 名称：`read_file`
- 参数：`path`
- 功能：读取指定文件内容

那么流程就会变成：

1. 用户说“帮我读取 `README.md` 并总结”
2. 模型判断需要调用 `read_file`
3. 模型生成参数 `{"path":"README.md"}`
4. 你的程序真的去读文件
5. 把文件内容传回模型
6. 模型再输出总结

也就是说，天气、时间、计算、读文件，只是工具能力不同，底层闭环完全一致。

## 九、落地时最容易忽略的 4 个细节

### 1. 工具描述要写清楚

模型能不能选对工具，很大程度取决于 `description`。

### 2. 参数 Schema 要尽量严格

参数类型、必填项、字段含义，最好都定义清楚。

### 3. 服务端一定要做参数校验

模型会尽量按 Schema 生成参数，但不代表 100% 正确。

尤其是读文件、执行命令、访问数据库这类工具，必须做边界控制。

### 4. 一定要设置退出条件

否则模型持续返回 `tool_calls` 时，程序可能会一直循环。

## 十、结尾

大模型本身擅长理解和生成，但它并不能天然连接真实世界。

Tool Calling 的价值，就在于给模型装上“手”和“脚”。

模型负责思考，程序负责执行，工具把两者连接起来。  
一旦这个闭环建立起来，大模型就不再只是一个聊天机器人，而开始具备完成任务的能力。

最后把全文压缩成一句话：

**Tool Calling 的本质，就是让模型负责“决定做什么”，让程序负责“真正去做”，再把结果返回给模型生成最终答案。**
