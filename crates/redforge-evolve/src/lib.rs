#![forbid(unsafe_code)]

//! Everything that proposes candidates with a language model or remembers past runs: the model
//! client, the evolution loop, the SQLite memory, review ingestion and the MCP server.
//!
//! `redforge-core` works without this crate; it is what brings the HTTP client and SQLite.

pub mod ai_client;
pub mod arena;
pub mod loop_engine;
pub mod mcp;
pub mod memory;
pub mod review_ingest;
