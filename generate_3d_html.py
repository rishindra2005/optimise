import json

data_file = "/home/rishi/Desktop/tmp/optimise/gpu_3d_sweep_results.json"
with open(data_file) as f:
    payload = json.load(f)

sweep_data = payload["sweep_data"]
vram_data = payload["vram_cliff_data"]

# Prepare Plotly 3D scatter and surface data
x_batch = [d["batch_size"] for d in sweep_data]
y_ctx = [d["prompt_tokens"] for d in sweep_data]
z_tps = [d["aggregate_decode_tps"] for d in sweep_data]
z_ttft = [d["ttft_ms"] for d in sweep_data]
z_single_tps = [d["stream_decode_tps"] for d in sweep_data]
bw_pct = [d["bw_saturation_pct"] for d in sweep_data]
bottleneck = [d["bottleneck"] for d in sweep_data]
text_hover = [
    f"Batch: {d['batch_size']}<br>Context: {d['prompt_tokens']} tok<br>Agg TPS: {d['aggregate_decode_tps']:.1f}<br>Single TPS: {d['stream_decode_tps']:.1f}<br>TTFT: {d['ttft_ms']:.1f}ms<br>BW: {d['effective_bw_gbs']:.1f} GB/s ({d['bw_saturation_pct']:.1f}%)<br>Regime: {d['bottleneck']}"
    for d in sweep_data
]

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>3D Bottleneck Landscape: Qwen 3.5 9B on RTX 4070 (0 CPU Offload)</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #0f172a;
            color: #f1f5f9;
            margin: 0;
            padding: 24px;
        }}
        h1, h2, h3 {{
            color: #38bdf8;
            margin-bottom: 8px;
        }}
        .card {{
            background: #1e293b;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
            border: 1px solid #334155;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .stat-box {{
            background: #0f172a;
            padding: 16px;
            border-radius: 8px;
            border-left: 4px solid #38bdf8;
        }}
        .stat-val {{
            font-size: 28px;
            font-weight: bold;
            color: #38bdf8;
            margin-top: 4px;
        }}
        .stat-label {{
            font-size: 13px;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 12px;
            font-size: 14px;
        }}
        th, td {{
            padding: 10px 14px;
            text-align: left;
            border-bottom: 1px solid #334155;
        }}
        th {{
            background-color: #0f172a;
            color: #38bdf8;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #243247;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 600;
        }}
        .badge-mem {{ background: #1e3a8a; color: #93c5fd; }}
        .badge-trans {{ background: #78350f; color: #fde68a; }}
        .badge-comp {{ background: #064e3b; color: #6ee7b7; }}
    </style>
</head>
<body>

    <h1>3D LLM Hardware Bottleneck Landscape</h1>
    <p style="color: #94a3b8; font-size: 16px;">
        Empirical evaluation of <strong>Qwen 3.5 9B (Q4_K_M)</strong> with <strong>0 CPU offload</strong> (100% on RTX 4070 Laptop GPU, 8GB GDDR6, 256 GB/s).
    </p>

    <div class="grid">
        <div class="stat-box">
            <div class="stat-label">Peak Single-Stream TPS</div>
            <div class="stat-val">43.3 tok/s</div>
            <div style="font-size: 12px; color: #64748b; margin-top: 4px;">Memory-Bandwidth Bound (77.5% GDDR6 bus)</div>
        </div>
        <div class="stat-box" style="border-left-color: #10b981;">
            <div class="stat-label">Peak Batched Throughput</div>
            <div class="stat-val" style="color: #10b981;">179.1 tok/s</div>
            <div style="font-size: 12px; color: #64748b; margin-top: 4px;">At Batch=16 (4.74x scaling via GEMM)</div>
        </div>
        <div class="stat-box" style="border-left-color: #f59e0b;">
            <div class="stat-label">KV-Cache Footprint</div>
            <div class="stat-val" style="color: #f59e0b;">32.25 KB/tok</div>
            <div style="font-size: 12px; color: #64748b; margin-top: 4px;">Hybrid SSM (only 8 attention layers)</div>
        </div>
        <div class="stat-box" style="border-left-color: #a855f7;">
            <div class="stat-label">Max Tested Context</div>
            <div class="stat-val" style="color: #a855f7;">49,152 tokens</div>
            <div style="font-size: 12px; color: #64748b; margin-top: 4px;">Fits in 6.84 GB / 8.19 GB VRAM (83.5%)</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Interactive 3D Surface: Batch Size &times; Context Length &times; Aggregate Throughput</h2>
        <p style="color: #94a3b8; font-size: 14px;">
            Click and drag to rotate in 3D. Notice the steep ascent along the <strong>Batch axis</strong> (moving from memory-bandwidth limit to compute saturation) and the gradual prefill dilution along the <strong>Context axis</strong>.
        </p>
        <div id="plot3d_tps" style="width: 100%; height: 600px;"></div>
    </div>

    <div class="card">
        <h2>2. Interactive 3D Surface: Time-To-First-Token (TTFT) Latency Landscape</h2>
        <p style="color: #94a3b8; font-size: 14px;">
            Prefill latency landscape across batch sizes and prompt lengths. Shows how TTFT stays under 200ms for short prompts and scales up to 4.1s for concurrent 1000-token prompt evaluations.
        </p>
        <div id="plot3d_ttft" style="width: 100%; height: 600px;"></div>
    </div>

    <div class="card">
        <h2>3. Roofline Analysis: Arithmetic Intensity vs Performance</h2>
        <p style="color: #94a3b8; font-size: 14px;">
            Empirical data points plotted against the physical hardware roofline of the RTX 4070 Laptop GPU (256 GB/s Memory Bandwidth ceiling vs 120 TFLOPS FP16 Tensor ceiling).
        </p>
        <div id="plot_roofline" style="width: 100%; height: 450px;"></div>
    </div>

    <div class="card">
        <h2>4. VRAM Context Scaling & Capacity Cliff (Phase 2)</h2>
        <p style="color: #94a3b8; font-size: 14px;">
            Linear progression of VRAM allocation as context size scales from 8K up to 49K tokens on the RTX 4070 (8,188 MiB).
        </p>
        <div id="plot_vram" style="width: 100%; height: 400px;"></div>
    </div>

    <div class="card">
        <h2>5. Complete Empirical Benchmark Table</h2>
        <table>
            <thead>
                <tr>
                    <th>Batch</th>
                    <th>Prompt (Tok)</th>
                    <th>TTFT (ms)</th>
                    <th>Single Stream (tok/s)</th>
                    <th>Aggregate (tok/s)</th>
                    <th>VRAM (MiB)</th>
                    <th>Memory BW</th>
                    <th>Saturation</th>
                    <th>Bottleneck Regime</th>
                </tr>
            </thead>
            <tbody>
"""

for d in sweep_data:
    b_class = "badge-mem" if "Memory" in d["bottleneck"] else ("badge-trans" if "Transition" in d["bottleneck"] else "badge-comp")
    html_content += f"""
                <tr>
                    <td><strong>{d['batch_size']}</strong></td>
                    <td>{d['prompt_tokens']}</td>
                    <td>{d['ttft_ms']:.1f} ms</td>
                    <td>{d['stream_decode_tps']:.1f}</td>
                    <td><strong style="color: #38bdf8;">{d['aggregate_decode_tps']:.1f}</strong></td>
                    <td>{d['vram_used_mib']} ({d['vram_util_pct']}%)</td>
                    <td>{d['effective_bw_gbs']:.1f} GB/s</td>
                    <td>{d['bw_saturation_pct']:.1f}%</td>
                    <td><span class="badge {b_class}">{d['bottleneck']}</span></td>
                </tr>"""

html_content += f"""
            </tbody>
        </table>
    </div>

    <script>
        const xBatch = {json.dumps(x_batch)};
        const yCtx = {json.dumps(y_ctx)};
        const zTps = {json.dumps(z_tps)};
        const zTtft = {json.dumps(z_ttft)};
        const hoverText = {json.dumps(text_hover)};

        // 1. 3D Throughput Plot
        const trace3d_tps = {{
            x: xBatch,
            y: yCtx,
            z: zTps,
            text: hoverText,
            hoverinfo: 'text',
            mode: 'markers',
            marker: {{
                size: 8,
                color: zTps,
                colorscale: 'Viridis',
                colorbar: {{ title: 'Agg TPS', thickness: 15 }},
                opacity: 0.95
            }},
            type: 'scatter3d'
        }};

        const layout3d_tps = {{
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#1e293b',
            scene: {{
                xaxis: {{ title: 'Batch Size (Parallel Slots)', color: '#94a3b8', gridcolor: '#334155' }},
                yaxis: {{ title: 'Prompt Tokens (Context)', color: '#94a3b8', gridcolor: '#334155' }},
                zaxis: {{ title: 'Aggregate TPS (tok/s)', color: '#38bdf8', gridcolor: '#334155' }},
                camera: {{ eye: {{ x: 1.6, y: -1.6, z: 1.2 }} }}
            }},
            margin: {{ l: 0, r: 0, b: 0, t: 30 }}
        }};
        Plotly.newPlot('plot3d_tps', [trace3d_tps], layout3d_tps);

        // 2. 3D TTFT Plot
        const trace3d_ttft = {{
            x: xBatch,
            y: yCtx,
            z: zTtft,
            text: hoverText,
            hoverinfo: 'text',
            mode: 'markers',
            marker: {{
                size: 8,
                color: zTtft,
                colorscale: 'Plasma',
                colorbar: {{ title: 'TTFT (ms)', thickness: 15 }},
                opacity: 0.95
            }},
            type: 'scatter3d'
        }};

        const layout3d_ttft = {{
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#1e293b',
            scene: {{
                xaxis: {{ title: 'Batch Size', color: '#94a3b8', gridcolor: '#334155' }},
                yaxis: {{ title: 'Prompt Tokens', color: '#94a3b8', gridcolor: '#334155' }},
                zaxis: {{ title: 'TTFT (ms)', color: '#f43f5e', gridcolor: '#334155' }},
                camera: {{ eye: {{ x: 1.5, y: -1.7, z: 1.3 }} }}
            }},
            margin: {{ l: 0, r: 0, b: 0, t: 30 }}
        }};
        Plotly.newPlot('plot3d_ttft', [trace3d_ttft], layout3d_ttft);

        // 3. Roofline Plot
        const intensities = [3.4, 6.8, 13.6, 27.2, 40.8, 54.4];
        const roofline_bw = intensities.map(i => Math.min(256.0 * i, 120000.0) / 1000.0);
        
        // Empirically measured points
        const emp_intensities = {json.dumps([d['arithmetic_intensity'] for d in sweep_data])};
        const emp_tflops = {json.dumps([d['compute_tflops'] for d in sweep_data])};

        const trace_roof_line = {{
            x: intensities,
            y: roofline_bw,
            mode: 'lines',
            name: 'RTX 4070 Theoretical Roofline (256 GB/s / 120 TFLOPS)',
            line: {{ color: '#38bdf8', width: 3, dash: 'dash' }}
        }};

        const trace_roof_pts = {{
            x: emp_intensities,
            y: emp_tflops,
            mode: 'markers',
            name: 'Empirical Measured Points (Batch 1 to 16)',
            marker: {{ size: 9, color: '#10b981' }}
        }};

        const layout_roof = {{
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#0f172a',
            xaxis: {{ title: 'Arithmetic Intensity (FLOPs / Byte)', color: '#94a3b8', gridcolor: '#334155' }},
            yaxis: {{ title: 'Attained Compute (TFLOPS)', color: '#38bdf8', gridcolor: '#334155' }},
            legend: {{ font: {{ color: '#f1f5f9' }} }},
            margin: {{ l: 60, r: 20, b: 50, t: 30 }}
        }};
        Plotly.newPlot('plot_roofline', [trace_roof_line, trace_roof_pts], layout_roof);

        // 4. VRAM Plot
        const vramData = {json.dumps(vram_data)};
        const ctxSizes = vramData.map(v => v.ctx_size);
        const vramMib = vramData.map(v => v.vram_mib);

        const trace_vram = {{
            x: ctxSizes,
            y: vramMib,
            mode: 'lines+markers',
            name: 'VRAM Consumed (MiB)',
            line: {{ color: '#f59e0b', width: 3 }},
            marker: {{ size: 8, color: '#f59e0b' }}
        }};

        const trace_vram_limit = {{
            x: [ctxSizes[0], ctxSizes[ctxSizes.length - 1]],
            y: [8188, 8188],
            mode: 'lines',
            name: 'RTX 4070 VRAM Hardware Ceiling (8188 MiB)',
            line: {{ color: '#ef4444', width: 2, dash: 'dot' }}
        }};

        const layout_vram = {{
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#0f172a',
            xaxis: {{ title: 'Total Context Window (Tokens)', color: '#94a3b8', gridcolor: '#334155' }},
            yaxis: {{ title: 'VRAM Usage (MiB)', color: '#f59e0b', gridcolor: '#334155', range: [4500, 8500] }},
            legend: {{ font: {{ color: '#f1f5f9' }} }},
            margin: {{ l: 60, r: 20, b: 50, t: 30 }}
        }};
        Plotly.newPlot('plot_vram', [trace_vram, trace_vram_limit], layout_vram);
    </script>
</body>
</html>
"""

with open("/home/rishi/Desktop/tmp/optimise/gpu_bottleneck_3d_viz.html", "w") as f:
    f.write(html_content)

print("Saved interactive 3D HTML dashboard to /home/rishi/Desktop/tmp/optimise/gpu_bottleneck_3d_viz.html")
