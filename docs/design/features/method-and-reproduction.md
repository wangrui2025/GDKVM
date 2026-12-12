# Method, demo and reproduction

稳定 ID：method-and-reproduction；范围：Localized project home / tool / reprod。

## 目标与来源

让读者理解论文方法，找到原始证据和实际复现入口，使用有明确限制的分割相关演示。

依据：[现有 Wish](../../wish/LATEST.md)、[现有 Design](../../../website/DESIGN.md)，2026-11-26 按原仓库内容整理；不宣称获得新的用户批准。

## 保护的体验与语义

保留准确出版、数据集和方法事实、双语访问、论文图、打印/海报及现有演示用途。演示不是临床结果或已验证复现；实验代码与网站表达的权威不得混淆。

允许更优布局、交互和技术实现；新目标须记录来源及时间，不把当前实现不足变成降低意图的理由。

## 实现与验收

[现有页面](../../../website/src/pages/[lang]/tool.astro) · [Design](../../../website/DESIGN.md) · [Dev / 验收入口](../../../website/DEVELOPMENT.md)。

核对论文来源、工具示例的限制、真实代码/数据/命令入口，检查语言切换、Dev 规定的桌面视口、海报/打印与现有 Dev 验收。

论文页入口由 `HomePage.astro` 提供本地数据，`PaperPage.astro` 渲染资源、架构图、摘要与引用。验收时核对实际生成的双语链接和图文，再对照 Dev 运行浏览器检查。

**守正出新 / Preserve the purpose, improve the design.** 保留有来源的目标、已确认的必要能力和重要约束；主动审视新的用户意图、更好的技术、智能、表达方式与成熟参考，比较现有方案和更优候选，并用真实验收验证改进。旧布局和实现不是上限；不能把推测冒充确认，或悄悄降低已确认的目标。
