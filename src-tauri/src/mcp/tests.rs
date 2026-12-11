use std::io::Cursor;
use std::path::Path;

use serde_json::{json, Value};

use super::*;
use crate::contract::Profile;

fn run_session(opts: McpOptions, lines_in: &[Value]) -> Vec<Value> {
    let payload = lines_in
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let mut reader = Cursor::new(payload.as_bytes());
    let mut out = Vec::new();
    serve_io_with(&mut reader, &mut out, opts).unwrap();
    String::from_utf8(out)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn protocol_negotiation_batching_structured_content_and_roots_response() {
    let tmp = tempfile::tempdir().unwrap();
    let sub = tmp.path().join("allowed_sub");
    std::fs::create_dir_all(&sub).unwrap();

    // 1. Unsupported version MUST fall back to latest `2025-06-18`, reject batch with -32600,
    //    accept client response to server-initiated `roots/list`, and emit `structuredContent` + compact text.
    let mut opts = McpOptions::default();
    opts.profile = Profile::Standard;
    opts.roots = vec![tmp.path().to_path_buf()];
    opts.workspace = Some(tmp.path().to_path_buf());
    opts.in_process_workers = true;

    let resps = run_session(
        opts.clone(),
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2099-01-01","capabilities":{"roots":{}}}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            // Client answers server-initiated roots/list -> MUST NOT trigger -32600!
            json!({"jsonrpc":"2.0","id":"srv-roots-1","result":{"roots":[{"uri": format!("file://{}", sub.display())}]}}),
            // Batch array in 2025-06-18 -> MUST reject with -32600!
            json!([{"jsonrpc":"2.0","id":2,"method":"ping"}]),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tmv_help","arguments":{"topic":"index"}}}),
            // Attempt to escape narrowed root -> MUST fail with E_PATH_DENIED!
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"tmv_denoise","arguments":{"input": sub.join("a.mrc").to_string_lossy(), "out": tmp.path().join("escape.mrc").to_string_lossy(), "dry_run": true}}}),
        ],
    );

    let init = resps.iter().find(|r| r.get("id") == Some(&json!(1))).unwrap();
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["capabilities"]["tools"]["listChanged"], false);

    // Server requested `roots/list` on notifications/initialized!
    assert!(resps.iter().any(|r| r.get("method") == Some(&json!("roots/list"))));

    // Client response `srv-roots-1` produced NO error!
    assert!(!resps.iter().any(|r| r.get("id") == Some(&json!("srv-roots-1")) && r.get("error").is_some()));

    // Batch in 2025-06-18 returned -32600!
    assert!(resps.iter().any(|r| r.get("error").and_then(|e| e.get("code")) == Some(&json!(-32600))));

    // 2025-06-18 tool call emits compact non-pretty JSON + structuredContent!
    let help = resps.iter().find(|r| r.get("id") == Some(&json!(3))).unwrap();
    assert_eq!(help["result"]["isError"], false);
    assert!(help["result"]["structuredContent"].is_object());
    let text = help["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!text.contains("\n  "), "expected compact JSON, got pretty JSON");

    // Narrowed root blocked write outside `allowed_sub`!
    let esc = resps.iter().find(|r| r.get("id") == Some(&json!(4))).unwrap();
    assert_eq!(esc["result"]["isError"], true);
    assert_eq!(esc["result"]["structuredContent"]["code"], "E_PATH_DENIED");

    // 2. Negotiating `2025-03-26`: accepts batch array AND omits `structuredContent`!
    let resps_mar = run_session(
        opts,
        &[
            json!({"jsonrpc":"2.0","id":10,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}),
            json!([
                {"jsonrpc":"2.0","id":11,"method":"ping"},
                {"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"tmv_help","arguments":{"topic":"conventions"}}}
            ]),
        ],
    );
    assert_eq!(resps_mar[0]["result"]["protocolVersion"], "2025-03-26");
    let batch = resps_mar[1].as_array().expect("expected JSON array batch response in 2025-03-26");
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0]["id"], 11);
    assert_eq!(batch[1]["id"], 12);
    assert!(
        batch[1]["result"].get("structuredContent").is_none(),
        "2025-03-26 must omit structuredContent"
    );
}

#[test]
fn legacy_19_golden_snapshot_and_profile_gating() {
    // 1. Legacy profile preserves all 19 historical tool names + tmv_view + tmv_job.
    let mut legacy_opts = McpOptions::default();
    legacy_opts.profile = Profile::Legacy;
    legacy_opts.in_process_workers = true;
    let resps = run_session(
        legacy_opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        ],
    );
    let tools = resps[1]["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    for expected in super::legacy::LEGACY_19_NAMES {
        assert!(names.contains(&expected), "legacy missing frozen tool `{expected}`");
    }
    assert!(names.contains(&"tmv_view"));
    assert!(names.contains(&"tmv_job"));

    // 2. L1 profile blocks L3 `tmv_pipeline` with `E_PROFILE_REQUIRED` and unknown keys with `validKeys`!
    let mut l1_opts = McpOptions::default();
    l1_opts.profile = Profile::L1;
    l1_opts.in_process_workers = true;
    let r_l1 = run_session(
        l1_opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"tmv_pipeline","arguments":{"nodes":[]}}}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tmv_denoise","arguments":{"input":"a.mrc","bogus_knob":123}}}),
        ],
    );
    assert_eq!(r_l1[1]["result"]["isError"], true);
    assert_eq!(r_l1[1]["result"]["structuredContent"]["code"], "E_PROFILE_REQUIRED");
    assert_eq!(r_l1[2]["result"]["isError"], true);
    assert_eq!(r_l1[2]["result"]["structuredContent"]["code"], "E_INVALID_ARGS");
    assert!(r_l1[2]["result"]["structuredContent"]["validKeys"].as_array().is_some());
}

#[test]
fn tmv_info_zero_gpu_init_and_view_audit_inline_png_and_resources_and_prompts() {
    let tmp = tempfile::tempdir().unwrap();
    let dims = [24usize, 24, 16];
    let vol: Vec<f32> = (0..dims[0] * dims[1] * dims[2])
        .map(|i| ((i % 24) as f32 * 0.35).sin() + ((i / 24) as f32 * 0.25).cos())
        .collect();
    let mrc = tmp.path().join("sample.mrc");
    crate::tomo::output::write_mrc(mrc.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();

    let mut opts = McpOptions::default();
    opts.profile = Profile::L2;
    opts.workspace = Some(tmp.path().to_path_buf());
    opts.in_process_workers = true;

    let resps = run_session(
        opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"tmv_info","arguments":{}}}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tmv_view","arguments":{"input": mrc.to_string_lossy(), "preset":"audit"}}}),
            json!({"jsonrpc":"2.0","id":4,"method":"resources/list"}),
            json!({"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"tmv://docs/conventions"}}),
            json!({"jsonrpc":"2.0","id":6,"method":"prompts/list"}),
            json!({"jsonrpc":"2.0","id":7,"method":"prompts/get","params":{"name":"lamella_audit","arguments":{"path": mrc.to_string_lossy()}}}),
        ],
    );

    // 1. tmv_info NEVER initializes GPU in MCP server!
    let info = &resps[1]["result"]["structuredContent"];
    assert_eq!(info["gpuInitInMcpProcess"], false);

    // 2. tmv_view returns both compact JSON metrics AND inline PNG `image` block!
    let view = &resps[2]["result"];
    assert_eq!(view["isError"], false, "view err: {view}");
    let blocks = view["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[1]["type"], "image");
    assert_eq!(blocks[1]["mimeType"], "image/png");
    assert!(!blocks[1]["data"].as_str().unwrap().is_empty());
    assert!(view["structuredContent"]["metrics"]["powerRatioInWedge"].is_number());

    // 3. Resources & prompts work cleanly
    assert!(!resps[3]["result"]["resources"].as_array().unwrap().is_empty());
    assert!(resps[4]["result"]["contents"][0]["text"].as_str().unwrap().contains("y_slope"));
    assert_eq!(resps[5]["result"]["prompts"].as_array().unwrap().len(), 3);
    assert!(resps[6]["result"]["messages"][0]["content"]["text"].as_str().unwrap().contains("tmv_view"));
}

#[test]
fn mcp_seg_learn_apply_eval_and_figure_render_bundle_dry_run_zero_side_effects() {
    let dir = tempfile::tempdir().unwrap();
    let dims = [20usize, 20, 12];
    let plane = dims[0] * dims[1];
    let mut vol = vec![0.0f32; plane * dims[2]];
    let mut gt_slices: Vec<(usize, Vec<u16>)> = Vec::new();
    for z in 0..dims[2] {
        let mut sl = vec![0u16; plane];
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let inside = (5..=14).contains(&x) && (5..=14).contains(&y) && (2..=9).contains(&z);
                vol[z * plane + y * dims[0] + x] = if inside { -4.0 } else { 2.0 };
                sl[y * dims[0] + x] = if inside { 1 } else { 2 };
            }
        }
        gt_slices.push((z, sl));
    }
    let vol_path = dir.path().join("synth.mrc");
    crate::tomo::output::write_mrc(vol_path.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();

    let mut scrib = crate::labels::Labels::new(dims[0], dims[1], dims[2]);
    let mut s5 = vec![0u16; plane];
    for y in 7..=12 {
        for x in 7..=12 {
            s5[y * dims[0] + x] = 1;
        }
    }
    for y in 0..=3 {
        for x in 0..=3 {
            s5[y * dims[0] + x] = 2;
        }
    }
    scrib.apply_classes(&[(5, s5)], 0);
    let scrib_path = dir.path().join("scribbles.labels.tif");
    scrib.write_stack(&scrib_path).unwrap();

    let mut gt = crate::labels::Labels::new(dims[0], dims[1], dims[2]);
    gt.apply_classes(&gt_slices, 0);
    let gt_path = dir.path().join("gt.labels.tif");
    gt.write_stack(&gt_path).unwrap();

    let model_path = dir.path().join("forest.tmvseg.json");
    let pred_path = dir.path().join("pred.labels.tif");
    let eval_json = dir.path().join("eval.json");

    // Also create a minimal bundle dir to verify `figure --render-bundle --dry-run` launches ZERO Chrome and writes ZERO PNG!
    let bdir = dir.path().join("bundle");
    std::fs::create_dir_all(&bdir).unwrap();
    let spec = crate::figure_spec::FigureSpecV2::default();
    std::fs::write(bdir.join("scene.figure.json"), serde_json::to_vec_pretty(&spec).unwrap()).unwrap();
    let dry_png = dir.path().join("should_not_exist.png");

    let mut opts = McpOptions::default();
    opts.profile = Profile::Legacy;
    opts.workspace = Some(dir.path().to_path_buf());
    opts.in_process_workers = true;

    // Step 1: seg_learn -> writes forest.tmvseg.json (dependent steps run turn-by-turn like real MCP!)
    let r_learn = run_session(
        opts.clone(),
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"tmv_seg_learn","arguments":{
                "input": vol_path.to_str().unwrap(),
                "scribbles": scrib_path.to_str().unwrap(),
                "out": model_path.to_str().unwrap(),
                "trees": 8
            }}}),
        ],
    );
    let learn_res = r_learn.iter().find(|r| r["id"] == 30).unwrap();
    assert_eq!(learn_res["result"]["isError"], false, "seg_learn: {learn_res}");
    assert!(model_path.is_file());

    // Step 2: seg_apply -> writes pred.labels.tif
    let r_apply = run_session(
        opts.clone(),
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"tmv_seg_apply","arguments":{
                "input": vol_path.to_str().unwrap(),
                "model": model_path.to_str().unwrap(),
                "out": pred_path.to_str().unwrap(),
                "tile_xy": 16,
                "tile_z": 8
            }}}),
        ],
    );
    let apply_res = r_apply.iter().find(|r| r["id"] == 31).unwrap();
    assert_eq!(apply_res["result"]["isError"], false, "seg_apply: {apply_res}");
    assert!(pred_path.is_file());

    // Step 3: seg_eval + figure(--render-bundle --dry-run) concurrently!
    let r_eval = run_session(
        opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":32,"method":"tools/call","params":{"name":"tmv_seg_eval","arguments":{
                "pred": pred_path.to_str().unwrap(),
                "gt": gt_path.to_str().unwrap(),
                "pixel": 10.0,
                "json": eval_json.to_str().unwrap()
            }}}),
            json!({"jsonrpc":"2.0","id":33,"method":"tools/call","params":{"name":"tmv_figure","arguments":{
                "render_bundle": bdir.to_str().unwrap(),
                "out": dry_png.to_str().unwrap(),
                "dry_run": true
            }}}),
        ],
    );
    let eval_res = r_eval.iter().find(|r| r["id"] == 32).unwrap();
    let fig_res = r_eval.iter().find(|r| r["id"] == 33).unwrap();
    assert_eq!(eval_res["result"]["isError"], false, "seg_eval: {eval_res}");
    assert!(eval_json.is_file());
    assert_eq!(fig_res["result"]["isError"], false, "figure render_bundle dry_run: {fig_res}");
    assert_eq!(fig_res["result"]["structuredContent"]["dryRun"], true);
    assert!(!dry_png.exists(), "render_bundle dry_run must NEVER write PNG!");
}

#[test]
fn mcp_standard_l3_ops_and_pipeline_and_type_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let dims = [20usize, 20, 12];
    let mut vol = vec![0.0f32; dims[0] * dims[1] * dims[2]];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                vol[(z * dims[1] + y) * dims[0] + x] = if (5..=7).contains(&z) { -4.0 } else { 0.5 };
            }
        }
    }
    let mrc = dir.path().join("sheet.mrc");
    crate::tomo::output::write_mrc(mrc.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();
    let out_lbl = dir.path().join("sheet_dag.labels.tif");

    let mut opts = McpOptions::default();
    opts.profile = Profile::Standard;
    opts.workspace = Some(dir.path().to_path_buf());
    opts.in_process_workers = true;

    let resps = run_session(
        opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            // Search L3 ops
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"tmv_ops","arguments":{"query":"sheet"}}}),
            // Static ScoreField -> LogOdds mismatch MUST be rejected with E_TYPE_MISMATCH!
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tmv_pipeline","arguments":{
                "nodes": [
                    {"id":"s","op":"seg.sheetness","input": mrc.to_string_lossy()},
                    {"id":"c","op":"seg.cut_unary"}
                ],
                "edges": [{"from_node":"s","from_port":"score","to_node":"c","to_port":"log_odds_fg"}]
            }}}),
            // Valid 4-node DAG runs cleanly and writes .labels.tif + .tmv-meta.json!
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"tmv_pipeline","arguments":{
                "name": "mcp_seg_dag",
                "nodes": [
                    {"id":"s","op":"seg.sheetness","input": mrc.to_string_lossy(),"sigma_nm":1.5},
                    {"id":"cal","op":"seg.score_to_logodds","threshold":0.4,"sigma_nm":2.5},
                    {"id":"cut","op":"seg.cut_unary","iterations":10,"threshold":0.2},
                    {"id":"save","op":"vol.save_labels","out": out_lbl.to_string_lossy()}
                ],
                "edges": [
                    {"from_node":"s","from_port":"score","to_node":"cal","to_port":"score"},
                    {"from_node":"cal","from_port":"log_odds","to_node":"cut","to_port":"log_odds_fg"},
                    {"from_node":"cut","from_port":"mask","to_node":"save","to_port":"mask"}
                ]
            }}}),
            // Pseudo-halves FSC rejection via tmv_op!
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"tmv_op","arguments":{
                "op": "qc.fsc_conical",
                "input": mrc.to_string_lossy(),
                "input_b": mrc.to_string_lossy(),
                "pixel": 10.0,
                "half_origin": "z_interleaved"
            }}}),
        ],
    );

    let r2 = resps.iter().find(|r| r["id"] == 2).unwrap();
    let r3 = resps.iter().find(|r| r["id"] == 3).unwrap();
    let r4 = resps.iter().find(|r| r["id"] == 4).unwrap();
    let r5 = resps.iter().find(|r| r["id"] == 5).unwrap();

    assert_eq!(r2["result"]["isError"], false);
    assert!(r2["result"]["structuredContent"]["returned"].as_u64().unwrap() <= 8);

    assert_eq!(r3["result"]["isError"], true);
    assert_eq!(r3["result"]["structuredContent"]["code"], "E_TYPE_MISMATCH");

    assert_eq!(r4["result"]["isError"], false, "dag err: {r4}");
    assert!(out_lbl.is_file());
    assert!(Path::new(&format!("{}.tmv-meta.json", out_lbl.display())).is_file());

    assert_eq!(r5["result"]["isError"], true);
    assert_eq!(r5["result"]["structuredContent"]["code"], "E_PSEUDO_HALVES");
}

#[test]
fn mcp_standard_tms1_script_help_check_and_sandbox_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let mut opts = McpOptions::default();
    opts.profile = Profile::Standard;
    opts.workspace = Some(dir.path().to_path_buf());
    opts.roots = vec![dir.path().to_path_buf()];
    opts.in_process_workers = true;

    let golden = r#"
P = params(d_min=35nm, d_max=65nm, psi_min=0.85, max_gap=45nm, step=1.5nm)
ves_c  = obj.cc(anchor.state(inp.anchor, "Inside"), conn=6, min_vol=1.5e4nm3)
vm     = obj.measure(ves_c, features=["volume", "deq", "sphericity", "closed"])
ves_ok = tbl.filter(vm, vm.closed and vm.sphericity >= P.psi_min and vm.deq_nm >= P.d_min and vm.deq_nm <= P.d_max)
ves    = obj.keep(ves_c, ves_ok)
az     = obj.cc(labels.material(inp.zone, "active_zone"), conn=6, min_vol=5e3nm3)
pairs  = tbl.filter(obj.dist(ves, az), dist_nm >= 0nm and dist_nm <= P.max_gap)
profs  = vol.sample_segment(inp.vol, pairs, step_nm=P.step)
seeds  = sta.seeds_from_pairs(pairs, origin="src_surface", axis="src_center_to_dst")
emit("vesicles", ves_ok); emit("tethers", profs); emit("seeds", seeds)
"#;

    let resps = run_session(
        opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            // 1. Single-source machine docs via `tmv_help(topic="script_api")`
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"tmv_help","arguments":{"topic":"script_api"}}}),
            // 2. Pure read-only dry_run check of Golden 2 via `tmv_op(op="script.run")` (zero disk writes!)
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tmv_op","arguments":{
                "op": "script.run",
                "recipe": golden,
                "dry_run": true
            }}}),
            // 3. Adversarial sandbox escape (`while true:`) rejected cleanly at dry_run!
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"tmv_op","arguments":{
                "op": "script.run",
                "recipe": "while true:\n  x = 1\n",
                "dry_run": true
            }}}),
        ],
    );

    let r2 = resps.iter().find(|r| r["id"] == 2).unwrap();
    let r3 = resps.iter().find(|r| r["id"] == 3).unwrap();
    let r4 = resps.iter().find(|r| r["id"] == 4).unwrap();

    assert_eq!(r2["result"]["isError"], false, "help err: {r2}");
    assert!(r2["result"]["structuredContent"]["content"].as_str().unwrap().contains("TMS-1"));

    assert_eq!(r3["result"]["isError"], false, "golden dry_run err: {r3}");
    assert_eq!(r3["result"]["structuredContent"]["dryRun"], true);
    assert_eq!(r3["result"]["structuredContent"]["scriptChecks"]["n0"]["ok"], true);
    // Verify pure read-only check wrote ZERO script files to workspace!
    assert!(!dir.path().join(".tmv").join("scripts").exists());

    assert_eq!(r4["result"]["isError"], true);
    let err_txt = r4["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(err_txt.contains("E_SANDBOX_FORBIDDEN"), "got: {err_txt}");
}

#[test]
fn mcp_standard_and_expert_profiles_expose_multiscale_pyramid_args() {
    let dir = tempfile::tempdir().unwrap();
    let mut opts = McpOptions::default();
    opts.profile = Profile::Standard;
    opts.roots = vec![dir.path().to_path_buf()];
    opts.workspace = Some(dir.path().to_path_buf());
    opts.in_process_workers = true;

    let resps = run_session(
        opts,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        ],
    );
    let list = resps.iter().find(|r| r["id"] == 2).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    let autoseg = tools.iter().find(|t| t["name"] == "tmv_autoseg").unwrap();
    let tune_props = autoseg["inputSchema"]["properties"]["tune"]["properties"].as_object().unwrap();
    assert!(tune_props.contains_key("pyramid_volumes"));
    assert!(tune_props.contains_key("no_auto_pyramid_volumes"));
    assert!(tune_props.contains_key("require_pyramid_volumes"));

    // L2 profile exposes both autoseg pyramid args and wedge emit_pyramid!
    let mut opts_exp = McpOptions::default();
    opts_exp.profile = Profile::L2;
    opts_exp.roots = vec![dir.path().to_path_buf()];
    opts_exp.workspace = Some(dir.path().to_path_buf());
    opts_exp.in_process_workers = true;
    let resps_exp = run_session(
        opts_exp,
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        ],
    );
    let tools_exp = resps_exp.iter().find(|r| r["id"] == 2).unwrap()["result"]["tools"].as_array().unwrap();
    let wedge = tools_exp.iter().find(|t| t["name"] == "tmv_wedge").unwrap();
    assert!(wedge["inputSchema"]["properties"].as_object().unwrap().contains_key("emit_pyramid"));
}
