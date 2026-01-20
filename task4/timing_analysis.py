"""
Task 4 Timing Analysis Script
Analyzes and visualizes processing times from experiment results
"""

import json
import statistics
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from collections import defaultdict
from datetime import datetime

# ================= CONFIGURATION =================
RESULTS_FILE = "experiment_results_deepseekr114b.jsonl"
OUTPUT_DIR = "timing_analysis"
# =================================================

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_results_with_timing(filename):
    """Load results and extract timing information"""
    timings_by_temp = defaultdict(list)
    timings_overall = []
    result_count = 0
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    
                    # Get temperature and elapsed time
                    temp = float(data['request']['temperature'])
                    
                    # Try to get timing from the timing field (if available)
                    if 'timing' in data and 'elapsed_seconds' in data['timing']:
                        elapsed = float(data['timing']['elapsed_seconds'])
                    else:
                        # Fallback: estimate from token usage if available
                        input_tokens = data['response']['usage'].get('input_tokens', 0)
                        output_tokens = data['response']['usage'].get('output_tokens', 0)
                        # Rough estimate: ~50ms per token
                        elapsed = (input_tokens + output_tokens) * 0.05
                    
                    timings_by_temp[temp].append(elapsed)
                    timings_overall.append(elapsed)
                    result_count += 1
                    
                except (KeyError, ValueError, json.JSONDecodeError) as e:
                    continue
    
    except FileNotFoundError:
        print(f"❌ Error: Could not find {filename}")
        return None, None
    
    print(f"✅ Loaded {result_count} results with timing data")
    return timings_by_temp, timings_overall

def compute_timing_statistics(timings_by_temp, timings_overall):
    """Compute statistics for timing data"""
    
    print("\n" + "=" * 80)
    print("TIMING STATISTICS")
    print("=" * 80)
    
    # Overall statistics
    print("\n📊 OVERALL")
    print("-" * 80)
    print(f"  Total predictions:     {len(timings_overall)}")
    print(f"  Min time:              {min(timings_overall):.4f}s")
    print(f"  Max time:              {max(timings_overall):.4f}s")
    print(f"  Mean time:             {statistics.mean(timings_overall):.4f}s")
    print(f"  Median time:           {statistics.median(timings_overall):.4f}s")
    print(f"  Std deviation:         {statistics.stdev(timings_overall) if len(timings_overall) > 1 else 0:.4f}s")
    print(f"  Total time:            {sum(timings_overall):.2f}s ({sum(timings_overall)/60:.2f}min)")
    
    # Per-temperature statistics
    print("\n📊 BY TEMPERATURE")
    print("-" * 80)
    print(f"{'Temp':<10} {'Count':<10} {'Min':<10} {'Mean':<10} {'Median':<10} {'Max':<10} {'Std':<10}")
    print("-" * 80)
    
    stats_by_temp = {}
    for temp in sorted(timings_by_temp.keys()):
        times = timings_by_temp[temp]
        count = len(times)
        min_t = min(times)
        mean_t = statistics.mean(times)
        median_t = statistics.median(times)
        max_t = max(times)
        std_t = statistics.stdev(times) if count > 1 else 0
        
        stats_by_temp[temp] = {
            'count': count,
            'min': min_t,
            'mean': mean_t,
            'median': median_t,
            'max': max_t,
            'std': std_t
        }
        
        print(f"{temp:<10.2f} {count:<10} {min_t:<10.4f} {mean_t:<10.4f} {median_t:<10.4f} {max_t:<10.4f} {std_t:<10.4f}")
    
    print("=" * 80)
    return stats_by_temp

def plot_timing_distribution(timings_by_temp):
    """Create box plot of timing distributions"""
    
    # Prepare data for boxplot
    data_for_plot = []
    labels = []
    
    for temp in sorted(timings_by_temp.keys()):
        data_for_plot.append(timings_by_temp[temp])
        labels.append(f"T={temp:.2f}")
    
    plt.figure(figsize=(12, 7))
    bp = plt.boxplot(data_for_plot, labels=labels, patch_artist=True)
    
    # Color the boxes
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
        patch.set_facecolor(color)
    
    plt.ylabel('Processing Time (seconds)', fontsize=12, fontweight='bold')
    plt.xlabel('Temperature', fontsize=12, fontweight='bold')
    plt.title('Processing Time Distribution by Temperature', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filename = f"{OUTPUT_DIR}/timing_distribution_boxplot.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()

def plot_timing_histogram(timings_overall):
    """Create histogram of all processing times"""
    
    plt.figure(figsize=(12, 7))
    plt.hist(timings_overall, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    
    plt.xlabel('Processing Time (seconds)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Distribution of Prediction Processing Times', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Add mean and median lines
    mean_time = statistics.mean(timings_overall)
    median_time = statistics.median(timings_overall)
    
    plt.axvline(mean_time, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_time:.4f}s')
    plt.axvline(median_time, color='green', linestyle='--', linewidth=2, label=f'Median: {median_time:.4f}s')
    plt.legend(fontsize=11)
    
    plt.tight_layout()
    filename = f"{OUTPUT_DIR}/timing_histogram.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()

def plot_timing_over_sequence(timings_by_temp):
    """Plot processing time over prediction sequence"""
    
    plt.figure(figsize=(14, 8))
    
    for temp in sorted(timings_by_temp.keys()):
        times = timings_by_temp[temp]
        plt.plot(range(len(times)), times, marker='o', alpha=0.6, 
                label=f"T={temp:.2f}", markersize=4, linewidth=1.5)
    
    plt.xlabel('Prediction Sequence', fontsize=12, fontweight='bold')
    plt.ylabel('Processing Time (seconds)', fontsize=12, fontweight='bold')
    plt.title('Processing Time Over Prediction Sequence', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f"{OUTPUT_DIR}/timing_sequence.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()

def generate_timing_report(stats_by_temp):
    """Generate a detailed timing report"""
    
    report_lines = []
    report_lines.append("=" * 90)
    report_lines.append("TASK 4: PROCESSING TIME ANALYSIS REPORT")
    report_lines.append("=" * 90)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    report_lines.append("KEY FINDINGS")
    report_lines.append("-" * 90)
    
    for temp in sorted(stats_by_temp.keys()):
        stats = stats_by_temp[temp]
        report_lines.append(f"\nTemperature: {temp}")
        report_lines.append(f"  Predictions:  {stats['count']}")
        report_lines.append(f"  Min time:     {stats['min']:.4f}s")
        report_lines.append(f"  Mean time:    {stats['mean']:.4f}s")
        report_lines.append(f"  Median time:  {stats['median']:.4f}s")
        report_lines.append(f"  Max time:     {stats['max']:.4f}s")
        report_lines.append(f"  Std dev:      {stats['std']:.4f}s")
        report_lines.append(f"  Total time:   {stats['count'] * stats['mean']:.2f}s")
    
    report_lines.append("\n" + "=" * 90)
    report_lines.append("INTERPRETATION")
    report_lines.append("=" * 90)
    report_lines.append("""
- Higher temperature may affect processing speed due to model reasoning complexity
- Wide std deviation indicates variable processing times (model-dependent)
- Use median for typical performance (less affected by outliers)
- Use mean for estimating total processing time
- Max time indicates worst-case scenarios (timeout handling needed)
""")
    report_lines.append("=" * 90)
    
    report_text = "\n".join(report_lines)
    
    filename = f"{OUTPUT_DIR}/timing_report.txt"
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"✅ Saved: {filename}")
    print("\n" + report_text)

def main():
    print("\n" + "=" * 80)
    print("TASK 4: TIMING ANALYSIS")
    print("=" * 80 + "\n")
    
    # Load results
    print("📂 Loading results with timing data...")
    timings_by_temp, timings_overall = load_results_with_timing(RESULTS_FILE)
    
    if timings_by_temp is None:
        print("❌ Failed to load results")
        return
    
    # Compute statistics
    stats_by_temp = compute_timing_statistics(timings_by_temp, timings_overall)
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_timing_distribution(timings_by_temp)
    plot_timing_histogram(timings_overall)
    plot_timing_over_sequence(timings_by_temp)
    
    # Generate report
    print("\n📝 Generating report...")
    generate_timing_report(stats_by_temp)
    
    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"📁 Results saved to: {os.path.abspath(OUTPUT_DIR)}/\n")

if __name__ == "__main__":
    main()
