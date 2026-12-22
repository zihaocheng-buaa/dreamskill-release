# 从个人会话学习并用于后续请求

[会话](conversation.json)中的用户要求主管周报简短并保留关键数字。[后续请求](request.json)提供了新的数字，[覆盖请求](override.json)明确要求这次只写一个自然段。

在仓库根目录配置 [config.yaml](../../config.yaml) 与本地 `.env`，选择同一个命名库运行三个命令。

```bash
uv run --locked dreamskill init --config config.yaml --library-id work
uv run --locked --env-file .env dreamskill learn --config config.yaml --library-id work --input examples/personalization/conversation.json
uv run --locked --env-file .env dreamskill use --config config.yaml --library-id work --input examples/personalization/request.json
uv run --locked --env-file .env dreamskill use --config config.yaml --library-id work --input examples/personalization/override.json
```

如需从种子开始，可建立另一个库。种子文件定义会议记录技能，初始化无需模型凭据。

```bash
uv run --locked dreamskill init --config config.yaml --library-id seeded \
  --skill meeting-notes=examples/personalization/seeds/meeting-notes/SKILL.md
```

在 `learn` 输出中查看 `published`、`adopted_count` 和 `final_snapshot_id`。验证通过的候选才进入正式库。到 `use` 输出中查看 `snapshot_id`、`selected_skills` 与 `response`。当前请求的明确要求优先，使用只读取正式快照。

[开发说明](../../docs/development.md)说明如何用 `read_run` 读取原始结果、用 `read_library` 读取历史快照。[本地 CLI 验证](../../docs/testing.md#命令与打包验收)用本机 HTTP 服务运行上述学习与使用流程。
