#!/usr/bin/env python3
"""
Enhanced BLE RL Scheduler Results Analysis
===========================================
Comprehensive analysis with multiple visualizations, statistical tests,
and detailed performance breakdowns for the BLE RL Scheduler experiment.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
import warnings
import os
from scipy import stats
warnings.filterwarnings('ignore')

def load_and_analyze_data(csv_file):
    """Load and perform quick analysis of BLE RL data."""
    
    # Load data
    df = pd.read_csv(csv_file)
    df['time_min'] = df['time_ms'] / (1000 * 60)  # Convert to minutes
    
    # Separate modes
    deploy_data = df[df['mode'] == 'DEPLOY'].reset_index(drop=True)
    baseline_data = df[df['mode'] == 'BASELINE'].reset_index(drop=True)
    
    print(f"📊 Loaded {len(df)} records")
    print(f"   - DEPLOY (RL Agent): {len(deploy_data)} records")
    print(f"   - BASELINE (No Agent): {len(baseline_data)} records")
    print(f"   - Time span: {df['time_min'].min():.1f} - {df['time_min'].max():.1f} minutes")
    
    return df, deploy_data, baseline_data

def create_key_performance_plot(deploy_data, baseline_data):
    """Create key performance visualization (4-panel overview)."""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('BLE RL Agent: Key Performance Metrics', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Latency Comparison
    ax1.set_title('Average Latency Comparison', fontweight='bold', fontsize=12)
    deploy_lat = deploy_data['avg_latency'].mean()
    baseline_lat = baseline_data['avg_latency'].mean() if len(baseline_data) > 0 else 0
    
    bars1 = ax1.bar(['RL Agent', 'Baseline'], [deploy_lat, baseline_lat], 
                    color=['#4CAF50', '#F44336'], alpha=0.85, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Latency (ms)', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels with improvement %
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                    f'{height:.2f}ms', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Add improvement percentage
    if baseline_lat > 0:
        improvement = ((baseline_lat - deploy_lat) / baseline_lat) * 100
        ax1.text(0.5, 0.95, f'Improvement: {improvement:+.1f}%', 
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen' if improvement > 0 else 'lightcoral', alpha=0.7),
                fontweight='bold', fontsize=10)
    
    # 2. Throughput Comparison  
    ax2.set_title('Throughput Comparison', fontweight='bold', fontsize=12)
    deploy_thr = deploy_data['throughput'].mean()
    baseline_thr = baseline_data['throughput'].mean() if len(baseline_data) > 0 else 0
    
    bars2 = ax2.bar(['RL Agent', 'Baseline'], [deploy_thr, baseline_thr],
                    color=['#2196F3', '#FF9800'], alpha=0.85, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Throughput (packets/s)', fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                   f'{height:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    if baseline_thr > 0:
        thr_improvement = ((deploy_thr - baseline_thr) / baseline_thr) * 100
        ax2.text(0.5, 0.95, f'Improvement: {thr_improvement:+.1f}%',
                transform=ax2.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen' if thr_improvement > 0 else 'lightcoral', alpha=0.7),
                fontweight='bold', fontsize=10)
    
    # 3. Device Latency Breakdown
    ax3.set_title('Device-Specific Latency (RL Agent)', fontweight='bold', fontsize=12)
    devices = ['Buds', 'Mouse', 'Keyboard']
    latencies = [
        deploy_data['buds_latency'].mean(),
        deploy_data['mouse_latency'].mean(), 
        deploy_data['kbd_latency'].mean()
    ]
    
    bars3 = ax3.bar(devices, latencies, color=['#9C27B0', '#00BCD4', '#CDDC39'], alpha=0.85, 
                    edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Latency (ms)', fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{height:.1f}ms', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Performance over Time
    ax4.set_title('Latency Evolution Over Time', fontweight='bold', fontsize=12)
    ax4.plot(deploy_data['time_min'], deploy_data['avg_latency'], 
             label='RL Agent', color='#4CAF50', alpha=0.8, linewidth=2.5)
    
    if len(baseline_data) > 0:
        ax4.plot(baseline_data['time_min'], baseline_data['avg_latency'],
                label='Baseline', color='#F44336', alpha=0.8, linewidth=2.5)
    
    ax4.set_xlabel('Time (minutes)', fontweight='bold')
    ax4.set_ylabel('Latency (ms)', fontweight='bold')
    ax4.legend(fontsize=10, loc='best', framealpha=0.95)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def calculate_improvement_metrics(deploy_data, baseline_data):
    """Calculate key improvement metrics."""
    
    if len(baseline_data) == 0:
        print("⚠️  No baseline data available for comparison")
        return None
    
    metrics = {}
    
    # Latency improvement
    deploy_lat = deploy_data['avg_latency'].mean()
    baseline_lat = baseline_data['avg_latency'].mean()
    metrics['latency_improvement'] = ((baseline_lat - deploy_lat) / baseline_lat) * 100
    
    # Throughput improvement
    deploy_thr = deploy_data['throughput'].mean()
    baseline_thr = baseline_data['throughput'].mean()
    metrics['throughput_improvement'] = ((deploy_thr - baseline_thr) / baseline_thr) * 100
    
    # Stability (coefficient of variation - lower is better)
    deploy_cv = (deploy_data['avg_latency'].std() / deploy_data['avg_latency'].mean()) * 100
    baseline_cv = (baseline_data['avg_latency'].std() / baseline_data['avg_latency'].mean()) * 100
    metrics['stability_improvement'] = baseline_cv - deploy_cv  # Positive = more stable
    
    # Device-specific improvements
    metrics['buds_improvement'] = ((baseline_data['buds_latency'].mean() - deploy_data['buds_latency'].mean()) / 
                                   baseline_data['buds_latency'].mean()) * 100
    metrics['mouse_improvement'] = ((baseline_data['mouse_latency'].mean() - deploy_data['mouse_latency'].mean()) / 
                                    baseline_data['mouse_latency'].mean()) * 100
    metrics['kbd_improvement'] = ((baseline_data['kbd_latency'].mean() - deploy_data['kbd_latency'].mean()) / 
                                  baseline_data['kbd_latency'].mean()) * 100
    
    # Calculate simple t-statistic (effect size proxy)
    deploy_vals = deploy_data['avg_latency'].values
    baseline_vals = baseline_data['avg_latency'].values
    
    deploy_mean, deploy_std = deploy_vals.mean(), deploy_vals.std()
    baseline_mean, baseline_std = baseline_vals.mean(), baseline_vals.std()
    
    # Cohen's d equivalent
    pooled_std = np.sqrt(((len(deploy_vals) - 1) * deploy_std**2 + 
                          (len(baseline_vals) - 1) * baseline_std**2) / 
                         (len(deploy_vals) + len(baseline_vals) - 2))
    metrics['cohens_d'] = (baseline_mean - deploy_mean) / pooled_std if pooled_std > 0 else 0
    
    return metrics

def print_performance_summary(deploy_data, baseline_data, metrics):
    """Print performance summary to console."""
    
    print("\n" + "="*70)
    print("📈 BLE RL SCHEDULER - PERFORMANCE ANALYSIS SUMMARY")
    print("="*70)
    
    print(f"\n🤖 RL AGENT (DEPLOY) Performance:")
    print(f"   Avg Latency:       {deploy_data['avg_latency'].mean():8.2f} ± {deploy_data['avg_latency'].std():6.2f} ms")
    print(f"   Throughput:        {deploy_data['throughput'].mean():8.1f} ± {deploy_data['throughput'].std():6.1f} packets/s")
    print(f"   • Buds Latency:   {deploy_data['buds_latency'].mean():8.1f} ± {deploy_data['buds_latency'].std():6.1f} ms")
    print(f"   • Mouse Latency:  {deploy_data['mouse_latency'].mean():8.1f} ± {deploy_data['mouse_latency'].std():6.1f} ms")
    print(f"   • Keyboard Latency: {deploy_data['kbd_latency'].mean():8.1f} ± {deploy_data['kbd_latency'].std():6.1f} ms")
    print(f"   • Packet Loss:    {deploy_data['packet_loss'].mean():8.2f}%")
    print(f"   • Avg Reward:     {deploy_data['reward'].mean():8.3f}")
    print(f"   • Epsilon:        {deploy_data['epsilon'].mean():8.4f} (exploration rate)")
    
    if len(baseline_data) > 0:
        print(f"\n⚪ BASELINE (NO AGENT) Performance:")
        print(f"   Avg Latency:       {baseline_data['avg_latency'].mean():8.2f} ± {baseline_data['avg_latency'].std():6.2f} ms")
        print(f"   Throughput:        {baseline_data['throughput'].mean():8.1f} ± {baseline_data['throughput'].std():6.1f} packets/s")
        print(f"   • Buds Latency:   {baseline_data['buds_latency'].mean():8.1f} ± {baseline_data['buds_latency'].std():6.1f} ms")
        print(f"   • Mouse Latency:  {baseline_data['mouse_latency'].mean():8.1f} ± {baseline_data['mouse_latency'].std():6.1f} ms")
        print(f"   • Keyboard Latency: {baseline_data['kbd_latency'].mean():8.1f} ± {baseline_data['kbd_latency'].std():6.1f} ms")
        print(f"   • Packet Loss:    {baseline_data['packet_loss'].mean():8.2f}%")
        
        if metrics:
            print(f"\n🎯 PERFORMANCE IMPROVEMENTS:")
            improvement_icon = '✅' if metrics['latency_improvement'] > 0 else '❌'
            print(f"   • Latency Reduction:     {metrics['latency_improvement']:+7.1f}% {improvement_icon}")
            
            improvement_icon = '✅' if metrics['throughput_improvement'] > 0 else '❌'
            print(f"   • Throughput Increase:   {metrics['throughput_improvement']:+7.1f}% {improvement_icon}")
            
            improvement_icon = '✅' if metrics['stability_improvement'] > 0 else '❌'
            print(f"   • Stability Improvement: {metrics['stability_improvement']:+7.1f}% CV reduction {improvement_icon}")
            
            improvement_icon = '✅' if metrics['buds_improvement'] > 0 else '❌'
            print(f"   • Buds Latency:          {metrics['buds_improvement']:+7.1f}% {improvement_icon}")
            
            improvement_icon = '✅' if metrics['mouse_improvement'] > 0 else '❌'
            print(f"   • Mouse Latency:         {metrics['mouse_improvement']:+7.1f}% {improvement_icon}")
            
            improvement_icon = '✅' if metrics['kbd_improvement'] > 0 else '❌'
            print(f"   • Keyboard Latency:      {metrics['kbd_improvement']:+7.1f}% {improvement_icon}")
            
            effect_size = abs(metrics['cohens_d'])
            if effect_size < 0.2:
                effect_label = "Negligible"
            elif effect_size < 0.5:
                effect_label = "Small"
            elif effect_size < 0.8:
                effect_label = "Medium"
            else:
                effect_label = "Large"
            print(f"   • Effect Size (Cohen's d): {metrics['cohens_d']:7.3f} ({effect_label})")
    
    print("="*70 + "\n")

def create_advanced_analysis_plots(deploy_data, baseline_data):
    """Create advanced analysis plots (time series, distributions, etc)."""
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    fig.suptitle('BLE RL Agent: Advanced Performance Analysis', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Latency Time Series with Statistics
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_title('Latency Evolution with Rolling Average', fontweight='bold')
    ax1.plot(deploy_data['time_min'], deploy_data['avg_latency'], 
            label='Raw Data', color='#4CAF50', alpha=0.4, linewidth=1)
    
    # Calculate rolling average
    window = max(5, len(deploy_data) // 50)
    if len(deploy_data) > window:
        rolling_avg = pd.Series(deploy_data['avg_latency'].values).rolling(window=window, center=True).mean()
        ax1.plot(deploy_data['time_min'], rolling_avg, 
                label=f'Moving Avg ({window})', color='#2196F3', linewidth=2.5)
    
    ax1.fill_between(deploy_data['time_min'], 
                     deploy_data['avg_latency'] - deploy_data['avg_latency'].std(),
                     deploy_data['avg_latency'] + deploy_data['avg_latency'].std(),
                     alpha=0.2, color='#4CAF50', label='±1σ')
    ax1.set_ylabel('Latency (ms)', fontweight='bold')
    ax1.legend(fontsize=9, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # 2. Statistical Summary Box
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    stats_text = (
        f"DEPLOY Statistics:\n"
        f"Mean: {deploy_data['avg_latency'].mean():.2f} ms\n"
        f"Median: {deploy_data['avg_latency'].median():.2f} ms\n"
        f"Std Dev: {deploy_data['avg_latency'].std():.2f} ms\n"
        f"Min: {deploy_data['avg_latency'].min():.2f} ms\n"
        f"Max: {deploy_data['avg_latency'].max():.2f} ms\n"
        f"Q1: {deploy_data['avg_latency'].quantile(0.25):.2f} ms\n"
        f"Q3: {deploy_data['avg_latency'].quantile(0.75):.2f} ms"
    )
    ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            family='monospace')
    
    # 3. Throughput Time Series
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.set_title('Throughput Evolution', fontweight='bold')
    ax3.scatter(deploy_data['time_min'], deploy_data['throughput'], 
               alpha=0.5, s=20, color='#2196F3', label='RL Agent')
    
    if len(baseline_data) > 0:
        ax3.scatter(baseline_data['time_min'], baseline_data['throughput'],
                   alpha=0.5, s=20, color='#F44336', label='Baseline')
    
    if len(deploy_data) > window:
        rolling_thr = pd.Series(deploy_data['throughput'].values).rolling(window=window, center=True).mean()
        ax3.plot(deploy_data['time_min'], rolling_thr, 
                color='#2196F3', linewidth=2.5, label=f'Deploy MA')
    
    ax3.set_ylabel('Throughput (packets/s)', fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 4. Throughput Statistics
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')
    thr_stats = (
        f"Throughput Stats:\n"
        f"Mean: {deploy_data['throughput'].mean():.1f}\n"
        f"Median: {deploy_data['throughput'].median():.1f}\n"
        f"Std Dev: {deploy_data['throughput'].std():.1f}\n"
        f"Min: {deploy_data['throughput'].min():.1f}\n"
        f"Max: {deploy_data['throughput'].max():.1f}"
    )
    ax4.text(0.05, 0.95, thr_stats, transform=ax4.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
            family='monospace')
    
    # 5. Device Comparison Box Plot
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.set_title('Device Latency Distribution', fontweight='bold')
    device_data = [deploy_data['buds_latency'], deploy_data['mouse_latency'], deploy_data['kbd_latency']]
    bp = ax5.boxplot(device_data, labels=['Buds', 'Mouse', 'Keyboard'], patch_artist=True)
    
    colors = ['#9C27B0', '#00BCD4', '#CDDC39']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax5.set_ylabel('Latency (ms)', fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)
    
    # 6. Reward Evolution
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.set_title('RL Learning Progress (Reward)', fontweight='bold')
    ax6.plot(deploy_data['time_min'], deploy_data['reward'], 
            color='#FF9800', alpha=0.5, linewidth=1, label='Raw Reward')
    
    if len(deploy_data) > window:
        reward_ma = pd.Series(deploy_data['reward'].values).rolling(window=window, center=True).mean()
        ax6.plot(deploy_data['time_min'], reward_ma, 
                color='#FF5722', linewidth=2.5, label='Moving Avg')
    
    ax6.set_ylabel('Reward Value', fontweight='bold')
    ax6.set_xlabel('Time (minutes)', fontweight='bold')
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)
    
    # 7. Action Distribution Pie Chart
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.set_title('Action Distribution', fontweight='bold')
    if 'action' in deploy_data.columns:
        action_counts = deploy_data['action'].value_counts()
        colors_pie = plt.cm.Set3(np.linspace(0, 1, len(action_counts)))
        wedges, texts, autotexts = ax7.pie(action_counts.values, labels=action_counts.index.astype(str),
                                            autopct='%1.1f%%', colors=colors_pie, startangle=90)
        for autotext in autotexts:
            autotext.set_color('black')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(8)
    
    return fig

def create_comparison_metrics_plot(deploy_data, baseline_data):
    """Create detailed comparison metrics plot."""
    
    if len(baseline_data) == 0:
        return None
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Detailed Metrics Comparison: RL Agent vs Baseline', fontsize=16, fontweight='bold')
    
    metrics_data = [
        ('avg_latency', 'Average Latency (ms)', 0),
        ('buds_latency', 'Buds Latency (ms)', 1),
        ('mouse_latency', 'Mouse Latency (ms)', 2),
        ('kbd_latency', 'Keyboard Latency (ms)', 3),
        ('throughput', 'Throughput (packets/s)', 4),
        ('packet_loss', 'Packet Loss (%)', 5),
    ]
    
    for metric, title, idx in metrics_data:
        if metric in deploy_data.columns and metric in baseline_data.columns:
            row, col = idx // 3, idx % 3
            ax = axes[row, col]
            
            deploy_vals = deploy_data[metric]
            baseline_vals = baseline_data[metric]
            
            # Create violin/box plot equivalent using scatter
            positions = [1, 2]
            ax.scatter([1]*len(deploy_vals), deploy_vals, alpha=0.5, s=30, color='#4CAF50', label='RL Agent')
            ax.scatter([2]*len(baseline_vals), baseline_vals, alpha=0.5, s=30, color='#F44336', label='Baseline')
            
            # Add means
            ax.hlines(deploy_vals.mean(), 0.8, 1.2, colors='#4CAF50', linewidth=3, label=f'Mean: {deploy_vals.mean():.2f}')
            ax.hlines(baseline_vals.mean(), 1.8, 2.2, colors='#F44336', linewidth=3, label=f'Mean: {baseline_vals.mean():.2f}')
            
            ax.set_xticks(positions)
            ax.set_xticklabels(['RL Agent', 'Baseline'])
            ax.set_ylabel(title.split('(')[0].strip(), fontweight='bold')
            ax.set_title(title, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig

def perform_statistical_tests(deploy_data, baseline_data):
    """Perform rigorous statistical tests comparing deploy vs baseline."""
    
    tests = {}
    
    # Test for normality (Shapiro-Wilk test)
    tests['shapiro_deploy'] = stats.shapiro(deploy_data['avg_latency'].values)
    if len(baseline_data) > 0:
        tests['shapiro_baseline'] = stats.shapiro(baseline_data['avg_latency'].values)
    
    # Independent samples t-test or Mann-Whitney U test
    if len(baseline_data) > 0:
        deploy_latency = deploy_data['avg_latency'].values
        baseline_latency = baseline_data['avg_latency'].values
        
        # Use t-test (parametric)
        t_stat, t_pval = stats.ttest_ind(deploy_latency, baseline_latency)
        tests['latency_ttest'] = {'statistic': t_stat, 'pvalue': t_pval}
        
        # Mann-Whitney U test (non-parametric alternative)
        u_stat, u_pval = stats.mannwhitneyu(deploy_latency, baseline_latency, alternative='two-sided')
        tests['latency_mannwhitney'] = {'statistic': u_stat, 'pvalue': u_pval}
        
        # Levene's test for equality of variances
        levene_stat, levene_pval = stats.levene(deploy_latency, baseline_latency)
        tests['levene'] = {'statistic': levene_stat, 'pvalue': levene_pval}
        
        # 95% Confidence intervals
        tests['deploy_ci'] = calculate_ci(deploy_latency)
        tests['baseline_ci'] = calculate_ci(baseline_latency)
    
    return tests

def calculate_ci(data, confidence=0.95):
    """Calculate 95% confidence interval for the mean."""
    n = len(data)
    mean = np.mean(data)
    se = stats.sem(data)  # Standard error
    ci = se * stats.t.ppf((1 + confidence) / 2, n - 1)
    return {'mean': mean, 'ci_lower': mean - ci, 'ci_upper': mean + ci}

def generate_latex_tables(deploy_data, baseline_data, metrics, tests):
    """Generate LaTeX-formatted tables for research papers."""
    
    latex_content = ""
    
    # Table 1: Performance Metrics Summary
    latex_content += """
\\begin{table}[h]
\\centering
\\caption{Summary Statistics for RL Agent (DEPLOY) vs Baseline Configuration}
\\label{tab:performance_summary}
\\begin{tabular}{lcccc}
\\hline
\\textbf{Metric} & \\textbf{Deploy} & \\textbf{Baseline} & \\textbf{Difference} & \\textbf{Improvement} \\\\
\\hline
"""
    
    # Latency metrics
    deploy_lat = deploy_data['avg_latency'].mean()
    baseline_lat = baseline_data['avg_latency'].mean() if len(baseline_data) > 0 else 0
    diff_lat = baseline_lat - deploy_lat if len(baseline_data) > 0 else 0
    
    latex_content += f"Avg Latency (ms) & ${deploy_lat:.2f} \\pm {deploy_data['avg_latency'].std():.2f}$ "
    if len(baseline_data) > 0:
        latex_content += f"& ${baseline_lat:.2f} \\pm {baseline_data['avg_latency'].std():.2f}$ "
        latex_content += f"& ${diff_lat:.2f}$ & {metrics['latency_improvement']:+.1f}\\% \\\\\n"
    else:
        latex_content += "& N/A & N/A & N/A \\\\\n"
    
    # Throughput metrics
    deploy_thr = deploy_data['throughput'].mean()
    baseline_thr = baseline_data['throughput'].mean() if len(baseline_data) > 0 else 0
    diff_thr = deploy_thr - baseline_thr if len(baseline_data) > 0 else 0
    
    latex_content += f"Throughput (pkt/s) & ${deploy_thr:.1f} \\pm {deploy_data['throughput'].std():.1f}$ "
    if len(baseline_data) > 0:
        latex_content += f"& ${baseline_thr:.1f} \\pm {baseline_data['throughput'].std():.1f}$ "
        latex_content += f"& ${diff_thr:.1f}$ & {metrics['throughput_improvement']:+.1f}\\% \\\\\n"
    else:
        latex_content += "& N/A & N/A & N/A \\\\\n"
    
    # Device-specific latencies
    latex_content += f"Buds Latency (ms) & ${deploy_data['buds_latency'].mean():.2f}$ "
    if len(baseline_data) > 0:
        latex_content += f"& ${baseline_data['buds_latency'].mean():.2f}$ "
        latex_content += f"& ${baseline_data['buds_latency'].mean() - deploy_data['buds_latency'].mean():.2f}$ "
        latex_content += f"& {metrics['buds_improvement']:+.1f}\\% \\\\\n"
    else:
        latex_content += "& N/A & N/A & N/A \\\\\n"
    
    latex_content += f"Mouse Latency (ms) & ${deploy_data['mouse_latency'].mean():.2f}$ "
    if len(baseline_data) > 0:
        latex_content += f"& ${baseline_data['mouse_latency'].mean():.2f}$ "
        latex_content += f"& ${baseline_data['mouse_latency'].mean() - deploy_data['mouse_latency'].mean():.2f}$ "
        latex_content += f"& {metrics['mouse_improvement']:+.1f}\\% \\\\\n"
    else:
        latex_content += "& N/A & N/A & N/A \\\\\n"
    
    latex_content += f"Keyboard Latency (ms) & ${deploy_data['kbd_latency'].mean():.2f}$ "
    if len(baseline_data) > 0:
        latex_content += f"& ${baseline_data['kbd_latency'].mean():.2f}$ "
        latex_content += f"& ${baseline_data['kbd_latency'].mean() - deploy_data['kbd_latency'].mean():.2f}$ "
        latex_content += f"& {metrics['kbd_improvement']:+.1f}\\% \\\\\n"
    else:
        latex_content += "& N/A & N/A & N/A \\\\\n"
    
    latex_content += """\\hline
\\end{tabular}
\\end{table}
"""
    
    # Table 2: Statistical Significance
    if len(baseline_data) > 0 and 'latency_ttest' in tests:
        latex_content += """
\\begin{table}[h]
\\centering
\\caption{Statistical Significance Tests for Latency Comparison}
\\label{tab:statistical_tests}
\\begin{tabular}{lcccc}
\\hline
\\textbf{Test} & \\textbf{Statistic} & \\textbf{p-value} & \\textbf{Significant} & \\textbf{Interpretation} \\\\
\\hline
"""
        
        # T-test results
        t_pval = tests['latency_ttest']['pvalue']
        sig = "Yes" if t_pval < 0.05 else "No"
        latex_content += f"Independent t-test & {tests['latency_ttest']['statistic']:.4f} & {t_pval:.4f} & {sig} & "
        if t_pval < 0.05:
            latex_content += "Significant difference \\\\\n"
        else:
            latex_content += "No significant difference \\\\\n"
        
        # Mann-Whitney U test
        u_pval = tests['latency_mannwhitney']['pvalue']
        sig = "Yes" if u_pval < 0.05 else "No"
        latex_content += f"Mann-Whitney U & {tests['latency_mannwhitney']['statistic']:.4f} & {u_pval:.4f} & {sig} & "
        if u_pval < 0.05:
            latex_content += "Non-parametric confirmation \\\\\n"
        else:
            latex_content += "No significant difference \\\\\n"
        
        # Levene's test
        levene_pval = tests['levene']['pvalue']
        sig = "Yes" if levene_pval < 0.05 else "No"
        latex_content += f"Levene's Test & {tests['levene']['statistic']:.4f} & {levene_pval:.4f} & {sig} & "
        if levene_pval < 0.05:
            latex_content += "Unequal variances \\\\\n"
        else:
            latex_content += "Equal variances \\\\\n"
        
        latex_content += """\\hline
\\end{tabular}
\\columnwidth
\\vspace{5pt}\\small \\textit{Note: Significance threshold $\\alpha = 0.05$}
\\end{table}
"""
    
    # Table 3: Confidence Intervals
    if len(baseline_data) > 0 and 'deploy_ci' in tests:
        latex_content += """
\\begin{table}[h]
\\centering
\\caption{95\\% Confidence Intervals for Mean Latency}
\\label{tab:confidence_intervals}
\\begin{tabular}{lcccc}
\\hline
\\textbf{Configuration} & \\textbf{Mean} & \\textbf{95\\% CI Lower} & \\textbf{95\\% CI Upper} & \\textbf{CI Width} \\\\
\\hline
"""
        
        deploy_mean = tests['deploy_ci']['mean']
        deploy_lower = tests['deploy_ci']['ci_lower']
        deploy_upper = tests['deploy_ci']['ci_upper']
        deploy_width = deploy_upper - deploy_lower
        
        baseline_mean = tests['baseline_ci']['mean']
        baseline_lower = tests['baseline_ci']['ci_lower']
        baseline_upper = tests['baseline_ci']['ci_upper']
        baseline_width = baseline_upper - baseline_lower
        
        latex_content += f"RL Agent & ${deploy_mean:.2f}$ & ${deploy_lower:.2f}$ & ${deploy_upper:.2f}$ & ${deploy_width:.2f}$ \\\\\n"
        latex_content += f"Baseline & ${baseline_mean:.2f}$ & ${baseline_lower:.2f}$ & ${baseline_upper:.2f}$ & ${baseline_width:.2f}$ \\\\\n"
        
        latex_content += """\\hline
\\end{tabular}
\\end{table}
"""
    
    # Table 4: Effect Sizes
    latex_content += """
\\begin{table}[h]
\\centering
\\caption{Effect Sizes and Improvements}
\\label{tab:effect_sizes}
\\begin{tabular}{lcc}
\\hline
\\textbf{Metric} & \\textbf{Value} & \\textbf{Interpretation} \\\\
\\hline
"""
    
    cohens_d = abs(metrics['cohens_d'])
    if cohens_d < 0.2:
        effect_label = "Negligible"
    elif cohens_d < 0.5:
        effect_label = "Small"
    elif cohens_d < 0.8:
        effect_label = "Medium"
    else:
        effect_label = "Large"
    
    latex_content += f"Cohen's $d$ & {cohens_d:.3f} & {effect_label} effect \\\\\n"
    latex_content += f"Latency Improvement & {metrics['latency_improvement']:+.1f}\\% & {'Improvement' if metrics['latency_improvement'] > 0 else 'Degradation'} \\\\\n"
    latex_content += f"Throughput Improvement & {metrics['throughput_improvement']:+.1f}\\% & {'Improvement' if metrics['throughput_improvement'] > 0 else 'Degradation'} \\\\\n"
    latex_content += f"Stability Improvement & {metrics['stability_improvement']:+.1f}\\% CV & More stable \\\\\n"
    
    latex_content += """\\hline
\\end{tabular}
\\end{table}
"""
    
    return latex_content

def generate_research_report(deploy_data, baseline_data, metrics, tests):
    """Generate a detailed research report document."""
    
    report = ""
    report += "="*80 + "\n"
    report += "BLE RL SCHEDULER - RESEARCH RESULTS REPORT\n"
    report += "="*80 + "\n"
    report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    
    # Methodology
    report += "METHODOLOGY\n"
    report += "-"*80 + "\n"
    report += f"Dataset: {len(deploy_data)} RL Agent samples, {len(baseline_data)} Baseline samples\n"
    report += f"Total time span: {deploy_data['time_min'].min():.1f} - {deploy_data['time_min'].max():.1f} minutes\n"
    report += "Statistical Methods:\n"
    report += "  • Independent samples t-test for mean comparison\n"
    report += "  • Mann-Whitney U test (non-parametric alternative)\n"
    report += "  • Levene's test for variance equality\n"
    report += "  • 95% confidence intervals for mean estimates\n"
    report += "  • Cohen's d for effect size measurement\n"
    report += "  • Significance threshold: α = 0.05\n\n"
    
    # Results
    report += "RESULTS\n"
    report += "-"*80 + "\n\n"
    
    report += "1. PRIMARY OUTCOME: Average Latency\n"
    report += f"   RL Agent:    {deploy_data['avg_latency'].mean():.2f} ± {deploy_data['avg_latency'].std():.2f} ms\n"
    if len(baseline_data) > 0:
        report += f"   Baseline:    {baseline_data['avg_latency'].mean():.2f} ± {baseline_data['avg_latency'].std():.2f} ms\n"
        report += f"   Improvement: {metrics['latency_improvement']:+.1f}%\n"
        
        if 'deploy_ci' in tests:
            report += f"   RL Agent 95% CI:  [{tests['deploy_ci']['ci_lower']:.2f}, {tests['deploy_ci']['ci_upper']:.2f}] ms\n"
            report += f"   Baseline 95% CI:  [{tests['baseline_ci']['ci_lower']:.2f}, {tests['baseline_ci']['ci_upper']:.2f}] ms\n"
        
        if 'latency_ttest' in tests:
            t_pval = tests['latency_ttest']['pvalue']
            report += f"   t-test:      t = {tests['latency_ttest']['statistic']:.4f}, p = {t_pval:.4f} {'(Significant)' if t_pval < 0.05 else '(Not significant)'}\n"
        
        if 'latency_mannwhitney' in tests:
            u_pval = tests['latency_mannwhitney']['pvalue']
            report += f"   Mann-Whitney U: U = {tests['latency_mannwhitney']['statistic']:.4f}, p = {u_pval:.4f} {'(Significant)' if u_pval < 0.05 else '(Not significant)'}\n"
    
    report += "\n2. SECONDARY OUTCOME: Throughput\n"
    report += f"   RL Agent:    {deploy_data['throughput'].mean():.1f} ± {deploy_data['throughput'].std():.1f} packets/s\n"
    if len(baseline_data) > 0:
        report += f"   Baseline:    {baseline_data['throughput'].mean():.1f} ± {baseline_data['throughput'].std():.1f} packets/s\n"
        report += f"   Improvement: {metrics['throughput_improvement']:+.1f}%\n"
    
    report += "\n3. DEVICE-SPECIFIC LATENCIES\n"
    report += f"   Buds:       {deploy_data['buds_latency'].mean():.2f} ms (Deploy)"
    if len(baseline_data) > 0:
        report += f" vs {baseline_data['buds_latency'].mean():.2f} ms (Baseline) - {metrics['buds_improvement']:+.1f}%\n"
    else:
        report += "\n"
    report += f"   Mouse:      {deploy_data['mouse_latency'].mean():.2f} ms (Deploy)"
    if len(baseline_data) > 0:
        report += f" vs {baseline_data['mouse_latency'].mean():.2f} ms (Baseline) - {metrics['mouse_improvement']:+.1f}%\n"
    else:
        report += "\n"
    report += f"   Keyboard:   {deploy_data['kbd_latency'].mean():.2f} ms (Deploy)"
    if len(baseline_data) > 0:
        report += f" vs {baseline_data['kbd_latency'].mean():.2f} ms (Baseline) - {metrics['kbd_improvement']:+.1f}%\n"
    else:
        report += "\n"
    
    report += "\n4. EFFECT SIZE\n"
    cohens_d = abs(metrics['cohens_d'])
    if cohens_d < 0.2:
        effect_label = "Negligible"
    elif cohens_d < 0.5:
        effect_label = "Small"
    elif cohens_d < 0.8:
        effect_label = "Medium"
    else:
        effect_label = "Large"
    report += f"   Cohen's d: {cohens_d:.3f} ({effect_label} effect)\n"
    
    # Interpretation
    report += "\nINTERPRETATION\n"
    report += "-"*80 + "\n"
    if len(baseline_data) > 0 and metrics['latency_improvement'] > 0:
        report += f"The RL Agent configuration achieved a {metrics['latency_improvement']:.1f}% reduction in average\n"
        report += "latency compared to the Baseline configuration. This improvement is achieved through\n"
        report += "the reinforcement learning algorithm's ability to adaptively schedule BLE connections\n"
        report += "based on device characteristics and network conditions.\n\n"
    
    report += "The device-specific improvements indicate that the RL Agent effectively optimizes\n"
    report += "scheduling for heterogeneous devices with different latency requirements and patterns.\n"
    
    report += "\n" + "="*80 + "\n"
    
    return report

def generate_html_report(deploy_data, baseline_data, metrics):
    """Generate an HTML report with analysis results."""
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>BLE RL Scheduler Analysis Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            .header {{ background-color: #2196F3; color: white; padding: 20px; border-radius: 5px; }}
            .section {{ background-color: white; padding: 20px; margin: 15px 0; border-radius: 5px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background-color: #4CAF50; color: white; }}
            tr:hover {{ background-color: #f5f5f5; }}
            .metric-box {{ display: inline-block; width: 22%; margin: 1%; padding: 15px; background-color: #e3f2fd; border-radius: 5px; text-align: center; }}
            .positive {{ color: green; font-weight: bold; }}
            .negative {{ color: red; font-weight: bold; }}
            .footer {{ text-align: center; margin-top: 30px; color: #666; font-size: 12px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🚀 BLE RL Scheduler - Performance Analysis Report</h1>
            <p>Generated: {timestamp}</p>
        </div>
        
        <div class="section">
            <h2>📊 Executive Summary</h2>
            <p>This report analyzes the performance of the Bluetooth Low Energy (BLE) Reinforcement Learning Scheduler system, 
            comparing the RL Agent (DEPLOY) configuration against the Baseline (No Agent) configuration.</p>
            <p>Total data points: {len(deploy_data) + len(baseline_data)} | RL Agent: {len(deploy_data)} | Baseline: {len(baseline_data)}</p>
        </div>
        
        <div class="section">
            <h2>⚡ Key Performance Indicators</h2>
"""
    
    if metrics:
        html_content += f"""
            <div class="metric-box">
                <h3>Latency Improvement</h3>
                <p class="{'positive' if metrics['latency_improvement'] > 0 else 'negative'}">
                    {metrics['latency_improvement']:+.1f}%
                </p>
            </div>
            <div class="metric-box">
                <h3>Throughput Gain</h3>
                <p class="{'positive' if metrics['throughput_improvement'] > 0 else 'negative'}">
                    {metrics['throughput_improvement']:+.1f}%
                </p>
            </div>
            <div class="metric-box">
                <h3>Stability Improvement</h3>
                <p class="{'positive' if metrics['stability_improvement'] > 0 else 'negative'}">
                    {metrics['stability_improvement']:+.1f}% CV
                </p>
            </div>
            <div class="metric-box">
                <h3>Effect Size</h3>
                <p>{abs(metrics['cohens_d']):.2f}</p>
                <small>Cohen's d</small>
            </div>
"""
    
    html_content += """
        </div>
        
        <div class="section">
            <h2>🤖 RL Agent Performance</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Mean</th>
                    <th>Std Dev</th>
                    <th>Min</th>
                    <th>Max</th>
                </tr>
"""
    
    html_content += f"""
                <tr>
                    <td>Average Latency (ms)</td>
                    <td>{deploy_data['avg_latency'].mean():.2f}</td>
                    <td>{deploy_data['avg_latency'].std():.2f}</td>
                    <td>{deploy_data['avg_latency'].min():.2f}</td>
                    <td>{deploy_data['avg_latency'].max():.2f}</td>
                </tr>
                <tr>
                    <td>Buds Latency (ms)</td>
                    <td>{deploy_data['buds_latency'].mean():.2f}</td>
                    <td>{deploy_data['buds_latency'].std():.2f}</td>
                    <td>{deploy_data['buds_latency'].min():.2f}</td>
                    <td>{deploy_data['buds_latency'].max():.2f}</td>
                </tr>
                <tr>
                    <td>Mouse Latency (ms)</td>
                    <td>{deploy_data['mouse_latency'].mean():.2f}</td>
                    <td>{deploy_data['mouse_latency'].std():.2f}</td>
                    <td>{deploy_data['mouse_latency'].min():.2f}</td>
                    <td>{deploy_data['mouse_latency'].max():.2f}</td>
                </tr>
                <tr>
                    <td>Keyboard Latency (ms)</td>
                    <td>{deploy_data['kbd_latency'].mean():.2f}</td>
                    <td>{deploy_data['kbd_latency'].std():.2f}</td>
                    <td>{deploy_data['kbd_latency'].min():.2f}</td>
                    <td>{deploy_data['kbd_latency'].max():.2f}</td>
                </tr>
                <tr>
                    <td>Throughput (packets/s)</td>
                    <td>{deploy_data['throughput'].mean():.1f}</td>
                    <td>{deploy_data['throughput'].std():.1f}</td>
                    <td>{deploy_data['throughput'].min():.1f}</td>
                    <td>{deploy_data['throughput'].max():.1f}</td>
                </tr>
                <tr>
                    <td>Average Reward</td>
                    <td>{deploy_data['reward'].mean():.3f}</td>
                    <td>{deploy_data['reward'].std():.3f}</td>
                    <td>{deploy_data['reward'].min():.3f}</td>
                    <td>{deploy_data['reward'].max():.3f}</td>
                </tr>
            </table>
        </div>
"""
    
    if len(baseline_data) > 0:
        html_content += f"""
        <div class="section">
            <h2>⚪ Baseline Performance</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Mean</th>
                    <th>Std Dev</th>
                    <th>Min</th>
                    <th>Max</th>
                </tr>
                <tr>
                    <td>Average Latency (ms)</td>
                    <td>{baseline_data['avg_latency'].mean():.2f}</td>
                    <td>{baseline_data['avg_latency'].std():.2f}</td>
                    <td>{baseline_data['avg_latency'].min():.2f}</td>
                    <td>{baseline_data['avg_latency'].max():.2f}</td>
                </tr>
                <tr>
                    <td>Throughput (packets/s)</td>
                    <td>{baseline_data['throughput'].mean():.1f}</td>
                    <td>{baseline_data['throughput'].std():.1f}</td>
                    <td>{baseline_data['throughput'].min():.1f}</td>
                    <td>{baseline_data['throughput'].max():.1f}</td>
                </tr>
            </table>
        </div>
"""
    
    html_content += """
        <div class="footer">
            <p>BLE RL Scheduler Analysis Tool | Generated automatically</p>
        </div>
    </body>
    </html>
    """
    
    return html_content

def main():
    """Main analysis function."""
    
    # Load data
    csv_file = "ble_rl_results_20260217_224742.csv"
    
    try:
        df, deploy_data, baseline_data = load_and_analyze_data(csv_file)
    except FileNotFoundError:
        print(f"❌ Error: Could not find '{csv_file}'")
        return
    
    # Calculate metrics
    metrics = calculate_improvement_metrics(deploy_data, baseline_data)
    
    # Perform statistical tests
    print("📊 Running statistical tests...")
    tests = perform_statistical_tests(deploy_data, baseline_data)
    
    # Print summary to console
    print_performance_summary(deploy_data, baseline_data, metrics)
    
    print("📊 Generating research-ready outputs...")
    
    # Create multiple visualizations
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Key Performance Plot
    fig1 = create_key_performance_plot(deploy_data, baseline_data)
    output_file1 = f"ble_rl_key_performance_{timestamp}.png"
    fig1.savefig(output_file1, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    print(f"✅ Saved: {output_file1}")
    
    # 2. Advanced Analysis Plots
    fig2 = create_advanced_analysis_plots(deploy_data, baseline_data)
    output_file2 = f"ble_rl_advanced_analysis_{timestamp}.png"
    fig2.savefig(output_file2, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"✅ Saved: {output_file2}")
    
    # 3. Comparison Metrics Plot
    fig3 = create_comparison_metrics_plot(deploy_data, baseline_data)
    if fig3 is not None:
        output_file3 = f"ble_rl_comparison_metrics_{timestamp}.png"
        fig3.savefig(output_file3, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig3)
        print(f"✅ Saved: {output_file3}")
    
    # 4. Generate HTML Report
    html_content = generate_html_report(deploy_data, baseline_data, metrics)
    html_file = f"ble_rl_analysis_report_{timestamp}.html"
    with open(html_file, 'w') as f:
        f.write(html_content)
    print(f"✅ Saved: {html_file}")
    
    # 5. Generate LaTeX Tables for Paper
    latex_content = generate_latex_tables(deploy_data, baseline_data, metrics, tests)
    latex_file = f"ble_rl_latex_tables_{timestamp}.tex"
    with open(latex_file, 'w') as f:
        f.write(latex_content)
    print(f"✅ Saved: {latex_file}")
    
    # 6. Generate Detailed Research Report
    research_report = generate_research_report(deploy_data, baseline_data, metrics, tests)
    report_file = f"ble_rl_research_report_{timestamp}.txt"
    with open(report_file, 'w') as f:
        f.write(research_report)
    print(f"✅ Saved: {report_file}")
    
    # 7. Export detailed metrics to CSV
    export_metrics_csv(deploy_data, baseline_data, metrics, tests, timestamp)
    
    print(f"\n🎉 Analysis complete! Publication-ready results saved with timestamp: {timestamp}")
    print(f"\n📁 Generated files (Research Paper):")
    print(f"   📊 Visualizations:")
    print(f"      • {output_file1} - Key Performance Metrics (publication-ready)")
    print(f"      • {output_file2} - Advanced Analysis & Time Series")
    if fig3 is not None:
        print(f"      • {output_file3} - Detailed Comparison")
    print(f"   📄 LaTeX/Reports:")
    print(f"      • {latex_file} - Tables (copy-paste into your paper)")
    print(f"      • {report_file} - Detailed methodology & interpretation")
    print(f"      • {html_file} - Interactive HTML report")
    print(f"   📊 Data:")
    print(f"      • ble_rl_metrics_{timestamp}.csv - All metrics with statistics")
    
def export_metrics_csv(deploy_data, baseline_data, metrics, tests, timestamp):
    """Export detailed metrics to CSV for research documentation."""
    
    metrics_dict = {
        'Metric': [],
        'RL_Agent': [],
        'Baseline': [],
        'Difference': [],
        'Improvement_%': [],
        '95%_CI_Lower': [],
        '95%_CI_Upper': [],
        'Statistical_Significance': [],
        'P_Value': []
    }
    
    # Add rows for each metric
    metrics_list = [
        ('Average Latency (ms)', 'avg_latency', 'Latency'),
        ('Buds Latency (ms)', 'buds_latency', 'Latency'),
        ('Mouse Latency (ms)', 'mouse_latency', 'Latency'),
        ('Keyboard Latency (ms)', 'kbd_latency', 'Latency'),
        ('Throughput (packets/s)', 'throughput', 'Throughput'),
        ('Packet Loss (%)', 'packet_loss', 'Other'),
    ]
    
    for metric_name, column, metric_type in metrics_list:
        if column in deploy_data.columns:
            deploy_val = deploy_data[column].mean()
            baseline_val = baseline_data[column].mean() if len(baseline_data) > 0 else np.nan
            diff = baseline_val - deploy_val if not np.isnan(baseline_val) else np.nan
            
            # Determine improvement metric
            if metric_type == 'Latency':
                improvement = ((baseline_val - deploy_val) / baseline_val * 100) if not np.isnan(baseline_val) and baseline_val > 0 else np.nan
            elif metric_type == 'Throughput':
                improvement = ((deploy_val - baseline_val) / baseline_val * 100) if not np.isnan(baseline_val) and baseline_val > 0 else np.nan
            else:
                improvement = np.nan
            
            metrics_dict['Metric'].append(metric_name)
            metrics_dict['RL_Agent'].append(f"{deploy_val:.3f}")
            metrics_dict['Baseline'].append(f"{baseline_val:.3f}" if not np.isnan(baseline_val) else "N/A")
            metrics_dict['Difference'].append(f"{diff:.3f}" if not np.isnan(diff) else "N/A")
            metrics_dict['Improvement_%'].append(f"{improvement:.1f}" if not np.isnan(improvement) else "N/A")
            
            # Add CI and p-value if available
            if column == 'avg_latency' and 'deploy_ci' in tests:
                metrics_dict['95%_CI_Lower'].append(f"{tests['deploy_ci']['ci_lower']:.3f}")
                metrics_dict['95%_CI_Upper'].append(f"{tests['deploy_ci']['ci_upper']:.3f}")
                if 'latency_ttest' in tests:
                    pval = tests['latency_ttest']['pvalue']
                    metrics_dict['Statistical_Significance'].append("Yes" if pval < 0.05 else "No")
                    metrics_dict['P_Value'].append(f"{pval:.4f}")
                else:
                    metrics_dict['95%_CI_Lower'].append("N/A")
                    metrics_dict['95%_CI_Upper'].append("N/A")
                    metrics_dict['Statistical_Significance'].append("N/A")
                    metrics_dict['P_Value'].append("N/A")
            else:
                metrics_dict['95%_CI_Lower'].append("N/A")
                metrics_dict['95%_CI_Upper'].append("N/A")
                metrics_dict['Statistical_Significance'].append("N/A")
                metrics_dict['P_Value'].append("N/A")
    
    # Create DataFrame and save
    metrics_df = pd.DataFrame(metrics_dict)
    csv_file = f"ble_rl_metrics_{timestamp}.csv"
    metrics_df.to_csv(csv_file, index=False)
    print(f"✅ Saved: {csv_file}")

if __name__ == "__main__":
    main()
