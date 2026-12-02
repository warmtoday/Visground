# 推送到 GitHub 操作指南

本目录已是一个完整的 git 仓库（含首次提交、MIT LICENSE、.gitignore）。

## 方式一：在本地直接推送（推荐）

```bash
# 1. 解压后进入仓库目录
cd visground_code

# 2. 在 GitHub 上新建一个公开空仓库（名字例如 visground），不要勾选 README

# 3. 绑定远程并推送
git remote add origin https://github.com/<你的用户名>/visground.git
git branch -M main
git push -u origin main
```

## 方式二：给 Kimi 一个 Token 由它推送

在 GitHub → Settings → Developer settings → Personal access tokens 生成一个
`repo` 权限的 token，粘贴给 Kimi 即可（用完建议撤销）。

## 发布前建议检查

- [ ] 仓库可见性设为 **Public**
- [ ] 仓库描述可写：Code for "VisGround: Visually-Grounded Reasoning Distillation
      for Lightweight Multimodal Large Language Models" (MDPI Informatics submission)
- [ ] Topics 建议：multimodal-llm, knowledge-distillation, qlora, visual-grounding,
      chain-of-thought, scienceqa, pope, hallucination
- [ ] 论文录用后可把 arXiv/DOI 链接补进 README 头部
