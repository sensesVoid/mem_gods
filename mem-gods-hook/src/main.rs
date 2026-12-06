use mem_gods_hook::bsc::is_py_space;
use mem_gods_hook::recall::{t0, t1, TIER_BUDGETS_T0, TIER_BUDGETS_T1};
use mem_gods_hook::render::{render_context, DEFAULT_BUDGET_CHARS};
use mem_gods_hook::scan::VectorStore;
use mem_gods_hook::scope::resolve_scope;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::env;
use std::io::{self, Read};
use std::path::PathBuf;

fn main() {
    let mut input = String::new();
    if io::stdin().read_to_string(&mut input).is_err() {
        return;
    }
    if input.trim().is_empty() {
        return;
    }
    let event: Value = match serde_json::from_str(&input) {
        Ok(v) => v,
        Err(_) => return,
    };

    let name = match event.get("hook_event_name").and_then(|v| v.as_str()) {
        Some(n) => n,
        None => return,
    };
    if name != "SessionStart" && name != "UserPromptSubmit" {
        // This binary is a read-only fast path. Extraction, retention and the
        // extract-job drain only exist in the Python hook, so accepting these
        // events silently would leave a scope that never learns anything.
        eprintln!(
            "mem-gods-hook: {name} needs the Python hook (`{0} -m mem_gods hook`); \
             this binary only serves SessionStart and UserPromptSubmit",
            std::env::var("MEM_GODS_PYTHON").unwrap_or_else(|_| "python".to_string())
        );
        return;
    }

    let cwd = event
        .get("cwd")
        .and_then(|v| v.as_str())
        .map(PathBuf::from)
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let override_dir = env::var("CLAUDE_PROJECT_DIR").ok();
    let scope = resolve_scope(&cwd, override_dir.as_deref());

    let conn = match Connection::open_with_flags(
        scope.join("memory.db"),
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    ) {
        Ok(c) => c,
        Err(_) => return,
    };

    let vectors = VectorStore::new(&scope);

    let hits = match name {
        "SessionStart" => match t0(&conn, scope.to_str().unwrap_or(""), TIER_BUDGETS_T0) {
            Ok(h) => h,
            Err(_) => return,
        },
        "UserPromptSubmit" => {
            let prompt = event.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            let cleaned: String = prompt.trim_matches(is_py_space).to_string();
            if cleaned.is_empty() {
                Vec::new()
            } else {
                match t1(&conn, &vectors, &cleaned, TIER_BUDGETS_T1) {
                    Ok(h) => h,
                    Err(_) => return,
                }
            }
        }
        _ => Vec::new(),
    };

    let text = render_context(&hits, DEFAULT_BUDGET_CHARS);
    if text.is_empty() {
        return;
    }

    let out = serde_json::json!({
        "hookSpecificOutput": {
            "hookEventName": name,
            "additionalContext": text,
        }
    });
    println!("{}", out);
}
