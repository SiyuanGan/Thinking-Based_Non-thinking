# Thinking-Based Non-Thinking (TNT)

Official implementation for the ACL 2026 paper:

> **Thinking-Based Non-Thinking: Solving the Reward Hacking Problem in Training Hybrid Reasoning Models via Reinforcement Learning**

## Overview

Large Reasoning Models achieve strong performance through Chain-of-Thought (CoT) reasoning, but this leads to the **overthinking problem** — excessive outputs that increase inference overhead. Hybrid reasoning models dynamically select between thinking and non-thinking modes, but training via Reinforcement Learning introduces a critical **reward hacking problem**: the model embeds reasoning within the non-thinking response (starting with `</think>`), obtaining higher rewards while actually performing thinking.

**TNT** solves this by leveraging the solution component of thinking-mode responses to adaptively determine the maximum token usage for the non-thinking mode, rather than imposing a uniform limit.

## Key Results

- **~50% token reduction** compared to base models
- **Significant accuracy improvement** while reducing token consumption
- **Optimal accuracy-efficiency trade-off** (highest Token Efficiency scores)
- **Reward hacking probability < 10%** across all tested datasets
- **Autonomous mode selection** based on query difficulty

## Method

For each prompt, TNT:

1. Samples $K$ responses and splits them into thinking-mode and non-thinking-mode sets
2. Computes the solution length (tokens after `</think>`) for each thinking-mode response
3. Sets the maximum token usage for non-thinking mode as the weighted average of these solution lengths
4. Applies a modified reward function that penalizes non-thinking responses exceeding this adaptive threshold

This adaptive threshold effectively detects and mitigates reward hacking, as the solution component closely aligns with what the non-thinking mode should produce.

## License

MIT License
