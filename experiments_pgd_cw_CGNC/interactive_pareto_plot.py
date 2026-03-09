import json
import plotly.graph_objects as go
import os

def generate_interactive_plot(json_path, output_html):
    if not os.path.exists(json_path):
        print(f"Error: Could not find {json_path}")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    fig = go.Figure()

    # 1. Plot all sampled combinations in background (grey)
    fig.add_trace(go.Scatter(
        x=data["all_points"]["x"],
        y=data["all_points"]["y"],
        mode='markers',
        marker=dict(color='rgba(150, 150, 150, 0.3)', size=6),
        name='Sampled Combinations',
        hoverinfo='skip'  # Ignore hover for background points
    ))

    # 2. Add Pareto Optimal curve (red)
    pareto_details = data["pareto_details"]
    x_val = [p["x"] for p in pareto_details]
    y_val = [p["y"] for p in pareto_details]
    
    # Create hover text breaking down features
    hover_texts = []
    for p in pareto_details:
        feature_str = ", ".join(map(str, p["features"]))
        # Wrap long text for better tooltip viewing
        wrapped_feat = "<br>".join([feature_str[i:i+60] for i in range(0, len(feature_str), 60)])
        hover_texts.append(f"Ablated: {p['x']}<br>Success Rate: {p['y']:.3f}<br>Features:<br>{wrapped_feat}")

    fig.add_trace(go.Scatter(
        x=x_val,
        y=y_val,
        mode='lines+markers',
        line=dict(color='red', width=3),
        marker=dict(color='red', size=8, line=dict(color='white', width=1)),
        name='Pareto Optimal (Max Defense)',
        text=hover_texts,
        hoverinfo='text'
    ))

    # 3. Formatting
    meta = data["metadata"]
    fig.update_layout(
        title=f"Interactive Combinatorial Feature Ablation<br><sup>PGD Attack Success Rate vs Ablated Features (imgs={meta['num_images']}, pool={meta['top_k_pool']}, samples/x={meta['samples_per_x']})</sup>",
        xaxis_title="Number of Features Ablated",
        yaxis_title="Attack Success Rate (Rock Python Classification %)",
        template="plotly_white",
        hovermode="closest",
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
    )

    fig.write_html(output_html)
    print(f"Interactive HTML plot effectively saved to: {output_html}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/Data_share/hongyi/INCV3_SAE/experiments_pgd_cw_CGNC/cascade_ablation_data.json")
    parser.add_argument("--output", type=str, default="/Data_share/hongyi/INCV3_SAE/figures/interactive_cascade_ablation.html")
    args = parser.parse_args()
    generate_interactive_plot(args.data, args.output)
