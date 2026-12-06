use crate::recall::Hit;
use crate::sanitize::wrap_untrusted;

pub const MAX_HOOK_CHARS: usize = 10_000;
pub const DEFAULT_BUDGET_CHARS: usize = 9_000;

pub fn render_context(hits: &[Hit], budget_chars: usize) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let budget = budget_chars.min(MAX_HOOK_CHARS);
    if budget == 0 {
        return String::new();
    }

    let mut blocks: Vec<String> = Vec::new();
    let mut used = 0usize;
    for hit in hits {
        let block = wrap_untrusted(&hit.text);
        let cost = block.chars().count() + if blocks.is_empty() { 0 } else { 1 };
        if used + cost > budget {
            break;
        }
        used += cost;
        blocks.push(block);
    }
    blocks.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recall::Hit;
    use crate::sanitize::UNTRUSTED_CLOSE;

    #[test]
    fn empty_hits_render_to_nothing() {
        assert_eq!(render_context(&[], DEFAULT_BUDGET_CHARS), "");
    }

    #[test]
    fn a_budget_of_zero_renders_to_nothing() {
        let hit = Hit {
            kind: "fact",
            id: 1,
            text: "x".into(),
            score: 1.0,
            tokens: 1,
        };
        assert_eq!(render_context(&[hit], 0), "");
    }

    #[test]
    fn an_overflowing_item_is_dropped_whole() {
        let hit = |id: i64, text: &str| Hit {
            kind: "fact",
            id,
            text: text.into(),
            score: 1.0,
            tokens: 1,
        };
        let out = render_context(&[hit(1, "one"), hit(2, &"x".repeat(400))], 300);
        assert!(out.contains("one"));
        assert!(!out.contains("xxxx"));
        assert!(out.ends_with(UNTRUSTED_CLOSE));
    }
}
