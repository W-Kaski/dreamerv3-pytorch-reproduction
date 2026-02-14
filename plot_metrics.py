import json
import matplotlib.pyplot as plt
import argparse
import os

def plot(logdirs, keys, output_name=None, max_steps=None, subplots=False):
    num_keys = len(keys)
    if subplots:
        fig, axes = plt.subplots(num_keys, 1, figsize=(12, 4 * num_keys), sharex=True)
        if num_keys == 1:
            axes = [axes]
    else:
        plt.figure(figsize=(12, 8))
        axes = [plt.gca()] * num_keys

    for logdir in logdirs:
        metrics_path = os.path.join(logdir, 'metrics.jsonl')
        if not os.path.exists(metrics_path):
            print(f"Warning: {metrics_path} not found. Skipping.")
            continue

        label_suffix = os.path.basename(logdir.rstrip('/'))
        
        for i, key in enumerate(keys):
            steps = []
            values = []
            with open(metrics_path, 'r') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        if key in data and 'step' in data:
                            if max_steps and data['step'] > max_steps:
                                continue
                            steps.append(data['step'])
                            values.append(data[key])
                    except json.JSONDecodeError:
                        continue
            
            if steps:
                ax = axes[i]
                ax.plot(steps, values, label=f"{label_suffix}: {key}", alpha=0.8)
                if subplots:
                    ax.set_ylabel(key)
                    ax.legend()
                    ax.grid(True, which="both", ls="-", alpha=0.5)

    if not subplots:
        plt.xlabel('Step')
        plt.ylabel('Value')
        plt.title(f'DreamerV3 Comparison (Max steps: {max_steps if max_steps else "All"})')
        plt.legend()
        plt.grid(True, which="both", ls="-", alpha=0.5)
    else:
        axes[-1].set_xlabel('Step')
        fig.suptitle(f'DreamerV3 Comparison (Max steps: {max_steps if max_steps else "All"})')
    
    plt.tight_layout()
    if not output_name:
        output_name = f'comparison_{"_".join(keys)}.png'
    
    plt.savefig(output_name, dpi=150)
    print(f"Comparison plot saved to: {output_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--logdirs', nargs='+', required=True, help='List of log directories to compare')
    parser.add_argument('--keys', nargs='+', default=['eval_return'], help='Metrics to plot')
    parser.add_argument('--out', type=str, default=None, help='Output filename')
    parser.add_argument('--max_steps', type=int, default=None, help='Limit the maximum steps to plot')
    parser.add_argument('--subplots', action='store_true', help='Plot each key in a separate subplot')
    args = parser.parse_args()
    
    plot(args.logdirs, args.keys, args.out, args.max_steps, args.subplots)
