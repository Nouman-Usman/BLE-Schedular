import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from datetime import datetime
import os
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class BLEAnalyzer:
    """Comprehensive analyzer for BLE RL Scheduler performance data."""
    
    def __init__(self, csv_file):
        """Initialize analyzer with data file."""
        self.csv_file = csv_file
        self.df = None
        self.deploy_data = None
        self.baseline_data = None
        self.load_data()
    
    def load_data(self):
        """Load and preprocess the data."""
        print(f"📊 Loading data from {self.csv_file}...")
        self.df = pd.read_csv(self.csv_file)
        
        # Convert time to minutes for better readability
        self.df['time_min'] = self.df['time_ms'] / (1000 * 60)
        
        # Separate DEPLOY and BASELINE data
        self.deploy_data = self.df[self.df['mode'] == 'DEPLOY'].copy()
        self.baseline_data = self.df[self.df['mode'] == 'BASELINE'].copy()
        
        print(f"✅ Data loaded successfully!")
        print(f"   - Total records: {len(self.df)}")
        print(f"   - DEPLOY records: {len(self.deploy_data)}")
        print(f"   - BASELINE records: {len(self.baseline_data)}")
        print(f"   - Time range: {self.df['time_min'].min():.1f} - {self.df['time_min'].max():.1f} minutes")
    
    def generate_summary_statistics(self):
        """Generate summary statistics for both modes."""
        
        metrics = ['avg_latency', 'buds_latency', 'mouse_latency', 'kbd_latency', 
                  'throughput', 'packet_loss', 'reward']
        
        print("\n" + "="*80)
        print("📈 PERFORMANCE SUMMARY STATISTICS")
        print("="*80)
        
        summary_stats = {}
        
        for metric in metrics:
            deploy_vals = self.deploy_data[metric]
            baseline_vals = self.baseline_data[metric] if len(self.baseline_data) > 0 else [0]
            
            deploy_mean = deploy_vals.mean()
            baseline_mean = np.mean(baseline_vals)
            improvement = ((baseline_mean - deploy_mean) / baseline_mean * 100) if baseline_mean != 0 else 0
            
            summary_stats[metric] = {
                'deploy_mean': deploy_mean,
                'deploy_std': deploy_vals.std(),
                'baseline_mean': baseline_mean,
                'baseline_std': np.std(baseline_vals),
                'improvement_%': improvement
            }
            
            print(f"\n{metric.upper().replace('_', ' ')}:")
            print(f"  DEPLOY:   {deploy_mean:.2f} ± {deploy_vals.std():.2f}")
            print(f"  BASELINE: {baseline_mean:.2f} ± {np.std(baseline_vals):.2f}")
            print(f"  IMPROVEMENT: {improvement:.1f}%")
        
        return summary_stats
    
    def plot_comprehensive_analysis(self):
        """Create a comprehensive analysis plot with multiple subplots."""
        
        fig = plt.figure(figsize=(20, 24))
        fig.suptitle('BLE RL Scheduler: Comprehensive Performance Analysis', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Create a complex grid layout
        gs = fig.add_gridspec(6, 4, hspace=0.3, wspace=0.3, height_ratios=[1, 1, 1, 1, 1, 1])
        
        # 1. Overall Performance Comparison (Bar Chart)
        ax1 = fig.add_subplot(gs[0, :2])
        self.plot_performance_bars(ax1)
        
        # 2. Device-Specific Latency Comparison
        ax2 = fig.add_subplot(gs[0, 2:])
        self.plot_device_latency_comparison(ax2)
        
        # 3. Time Series - Latency Evolution
        ax3 = fig.add_subplot(gs[1, :])
        self.plot_latency_evolution(ax3)
        
        # 4. Time Series - Throughput Evolution  
        ax4 = fig.add_subplot(gs[2, :])
        self.plot_throughput_evolution(ax4)
        
        # 5. Reward Evolution (RL Learning Progress)
        ax5 = fig.add_subplot(gs[3, :2])
        self.plot_reward_evolution(ax5)
        
        # 6. Action Distribution
        ax6 = fig.add_subplot(gs[3, 2:])
        self.plot_action_distribution(ax6)
        
        # 7. Latency Distribution (Violin plots)
        ax7 = fig.add_subplot(gs[4, :2])
        self.plot_latency_distribution(ax7)
        
        # 8. Throughput vs Latency Scatter
        ax8 = fig.add_subplot(gs[4, 2:])
        self.plot_throughput_latency_relationship(ax8)
        
        # 9. Statistical Significance Tests
        ax9 = fig.add_subplot(gs[5, :])
        self.plot_statistical_tests(ax9)
        
        plt.tight_layout()
        return fig
    
    def plot_performance_bars(self, ax):
        """Plot overall performance comparison bars."""
        
        deploy_latency = self.deploy_data['avg_latency'].mean()
        baseline_latency = self.baseline_data['avg_latency'].mean() if len(self.baseline_data) > 0 else 0
        
        deploy_throughput = self.deploy_data['throughput'].mean()
        baseline_throughput = self.baseline_data['throughput'].mean() if len(self.baseline_data) > 0 else 0
        
        categories = ['Avg Latency (ms)', 'Throughput (packets/s)']
        deploy_vals = [deploy_latency, deploy_throughput]
        baseline_vals = [baseline_latency, baseline_throughput]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, deploy_vals, width, label='RL Agent (DEPLOY)', 
                      color='#2196F3', alpha=0.8)
        bars2 = ax.bar(x + width/2, baseline_vals, width, label='Baseline (No Agent)', 
                      color='#F44336', alpha=0.8)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Values')
        ax.set_title('Overall Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.legend()
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                   f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        for bar in bars2:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
    
    def plot_device_latency_comparison(self, ax):
        """Plot device-specific latency comparison."""
        
        devices = ['Buds', 'Mouse', 'Keyboard']
        deploy_latencies = [
            self.deploy_data['buds_latency'].mean(),
            self.deploy_data['mouse_latency'].mean(),
            self.deploy_data['kbd_latency'].mean()
        ]
        
        if len(self.baseline_data) > 0:
            baseline_latencies = [
                self.baseline_data['buds_latency'].mean(),
                self.baseline_data['mouse_latency'].mean(),
                self.baseline_data['kbd_latency'].mean()
            ]
        else:
            baseline_latencies = [0, 0, 0]
        
        x = np.arange(len(devices))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, deploy_latencies, width, label='RL Agent', 
                      color='#4CAF50', alpha=0.8)
        bars2 = ax.bar(x + width/2, baseline_latencies, width, label='Baseline', 
                      color='#FF9800', alpha=0.8)
        
        ax.set_xlabel('Device Type')
        ax.set_ylabel('Latency (ms)')
        ax.set_title('Device-Specific Latency Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(devices)
        ax.legend()
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=9)
        
        for bar in bars2:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    def plot_latency_evolution(self, ax):
        """Plot latency evolution over time."""
        
        # Plot DEPLOY data
        ax.plot(self.deploy_data['time_min'], self.deploy_data['avg_latency'], 
               label='RL Agent Avg Latency', color='#2196F3', linewidth=2, alpha=0.8)
        
        ax.plot(self.deploy_data['time_min'], self.deploy_data['buds_latency'], 
               label='Buds Latency', color='#4CAF50', linewidth=1, alpha=0.7)
        
        ax.plot(self.deploy_data['time_min'], self.deploy_data['mouse_latency'], 
               label='Mouse Latency', color='#FF9800', linewidth=1, alpha=0.7)
        
        # Plot BASELINE data if available
        if len(self.baseline_data) > 0:
            ax.plot(self.baseline_data['time_min'], self.baseline_data['avg_latency'], 
                   label='Baseline Avg Latency', color='#F44336', linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Latency (ms)')
        ax.set_title('Latency Evolution Over Time')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Add mode transition markers
        if len(self.baseline_data) > 0:
            transition_times = self.df[self.df['mode'].shift() != self.df['mode']]['time_min']
            for t in transition_times:
                ax.axvline(x=t, color='red', linestyle='--', alpha=0.5, linewidth=1)
    
    def plot_throughput_evolution(self, ax):
        """Plot throughput evolution over time."""
        
        # Plot throughput with moving average
        window_size = 10
        
        if len(self.deploy_data) > window_size:
            deploy_ma = self.deploy_data.set_index('time_min')['throughput'].rolling(window=window_size).mean()
            ax.plot(deploy_ma.index, deploy_ma.values, 
                   label=f'RL Agent (MA-{window_size})', color='#2196F3', linewidth=2)
        
        if len(self.baseline_data) > window_size:
            baseline_ma = self.baseline_data.set_index('time_min')['throughput'].rolling(window=window_size).mean()
            ax.plot(baseline_ma.index, baseline_ma.values, 
                   label=f'Baseline (MA-{window_size})', color='#F44336', linewidth=2)
        
        # Raw data as scatter
        ax.scatter(self.deploy_data['time_min'], self.deploy_data['throughput'], 
                  alpha=0.3, s=10, color='#2196F3', label='RL Agent (Raw)')
        
        if len(self.baseline_data) > 0:
            ax.scatter(self.baseline_data['time_min'], self.baseline_data['throughput'], 
                      alpha=0.3, s=10, color='#F44336', label='Baseline (Raw)')
        
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Throughput (packets/s)')
        ax.set_title('Throughput Performance Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def plot_reward_evolution(self, ax):
        """Plot RL reward evolution (learning progress)."""
        
        if len(self.deploy_data) > 0:
            # Moving average of rewards
            window_size = 20
            rewards_ma = self.deploy_data.set_index('time_min')['reward'].rolling(window=window_size).mean()
            
            ax.plot(self.deploy_data['time_min'], self.deploy_data['reward'], 
                   alpha=0.4, color='gray', linewidth=0.5, label='Raw Reward')
            ax.plot(rewards_ma.index, rewards_ma.values, 
                   color='#4CAF50', linewidth=2, label=f'Moving Average ({window_size})')
            
            # Add epsilon (exploration) on secondary y-axis
            ax2 = ax.twinx()
            ax2.plot(self.deploy_data['time_min'], self.deploy_data['epsilon'], 
                    color='#FF9800', linewidth=1.5, linestyle='--', label='Epsilon (Exploration)', alpha=0.7)
            ax2.set_ylabel('Epsilon Value', color='#FF9800')
            ax2.tick_params(axis='y', labelcolor='#FF9800')
        
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Reward Value')
        ax.set_title('RL Learning Progress (Reward Evolution)')
        ax.legend(loc='upper left')
        if 'ax2' in locals():
            ax2.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    def plot_action_distribution(self, ax):
        """Plot distribution of actions taken by RL agent."""
        
        if len(self.deploy_data) > 0 and 'action' in self.deploy_data.columns:
            action_counts = self.deploy_data['action'].value_counts()
            
            bars = ax.bar(action_counts.index.astype(str), action_counts.values, 
                         color='#673AB7', alpha=0.7)
            
            ax.set_xlabel('Action ID')
            ax.set_ylabel('Frequency')
            ax.set_title('RL Agent Action Distribution')
            
            # Add percentage labels
            total = action_counts.sum()
            for bar, count in zip(bars, action_counts.values):
                percentage = (count / total) * 100
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                       f'{percentage:.1f}%', ha='center', va='bottom', fontsize=9)
        else:
            ax.text(0.5, 0.5, 'No action data available', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('RL Agent Action Distribution')
    
    def plot_latency_distribution(self, ax):
        """Plot latency distribution using violin plots."""
        
        # Prepare data for violin plot
        data_to_plot = []
        labels = []
        
        if len(self.deploy_data) > 0:
            data_to_plot.extend([
                self.deploy_data['avg_latency'],
                self.deploy_data['buds_latency'],
                self.deploy_data['mouse_latency']
            ])
            labels.extend(['RL Agent\nAverage', 'RL Agent\nBuds', 'RL Agent\nMouse'])
        
        if len(self.baseline_data) > 0:
            data_to_plot.extend([
                self.baseline_data['avg_latency'],
                self.baseline_data['buds_latency'],
                self.baseline_data['mouse_latency']
            ])
            labels.extend(['Baseline\nAverage', 'Baseline\nBuds', 'Baseline\nMouse'])
        
        if data_to_plot:
            parts = ax.violinplot(data_to_plot, positions=range(len(data_to_plot)), showmeans=True)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right')
        
        ax.set_ylabel('Latency (ms)')
        ax.set_title('Latency Distribution (Violin Plot)')
        ax.grid(True, alpha=0.3)
    
    def plot_throughput_latency_relationship(self, ax):
        """Plot relationship between throughput and latency."""
        
        # Scatter plot
        if len(self.deploy_data) > 0:
            ax.scatter(self.deploy_data['throughput'], self.deploy_data['avg_latency'], 
                      alpha=0.6, s=30, color='#2196F3', label='RL Agent', edgecolors='black', linewidth=0.5)
        
        if len(self.baseline_data) > 0:
            ax.scatter(self.baseline_data['throughput'], self.baseline_data['avg_latency'], 
                      alpha=0.6, s=30, color='#F44336', label='Baseline', edgecolors='black', linewidth=0.5)
        
        # Add trend line for deploy data
        if len(self.deploy_data) > 1:
            z = np.polyfit(self.deploy_data['throughput'], self.deploy_data['avg_latency'], 1)
            p = np.poly1d(z)
            ax.plot(self.deploy_data['throughput'], p(self.deploy_data['throughput']), 
                   "--", alpha=0.8, linewidth=2, color='#2196F3')
        
        ax.set_xlabel('Throughput (packets/s)')
        ax.set_ylabel('Average Latency (ms)')
        ax.set_title('Throughput vs Latency Relationship')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def plot_statistical_tests(self, ax):
        """Perform and visualize statistical significance tests."""
        
        if len(self.baseline_data) == 0:
            ax.text(0.5, 0.5, 'No baseline data available for statistical comparison', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title('Statistical Significance Tests')
            return
        
        metrics = ['avg_latency', 'buds_latency', 'mouse_latency', 'throughput']
        p_values = []
        effect_sizes = []
        metric_names = []
        
        for metric in metrics:
            if metric in self.deploy_data.columns and metric in self.baseline_data.columns:
                deploy_vals = self.deploy_data[metric].dropna()
                baseline_vals = self.baseline_data[metric].dropna()
                
                if len(deploy_vals) > 1 and len(baseline_vals) > 1:
                    # Perform t-test
                    t_stat, p_val = stats.ttest_ind(deploy_vals, baseline_vals)
                    p_values.append(p_val)
                    
                    # Calculate Cohen's d (effect size)
                    pooled_std = np.sqrt(((len(deploy_vals) - 1) * deploy_vals.var() + 
                                         (len(baseline_vals) - 1) * baseline_vals.var()) / 
                                        (len(deploy_vals) + len(baseline_vals) - 2))
                    cohen_d = (deploy_vals.mean() - baseline_vals.mean()) / pooled_std
                    effect_sizes.append(abs(cohen_d))
                    metric_names.append(metric.replace('_', ' ').title())
        
        if p_values:
            # Create bar plot of p-values
            colors = ['red' if p < 0.05 else 'orange' if p < 0.1 else 'gray' for p in p_values]
            bars = ax.bar(range(len(p_values)), p_values, color=colors, alpha=0.7)
            
            ax.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='p=0.05')
            ax.axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='p=0.1')
            
            ax.set_xlabel('Metrics')
            ax.set_ylabel('p-value')
            ax.set_title('Statistical Significance Tests (T-test p-values)')
            ax.set_xticks(range(len(metric_names)))
            ax.set_xticklabels(metric_names, rotation=45, ha='right')
            ax.legend()
            
            # Add p-value labels on bars
            for i, (bar, p_val) in enumerate(zip(bars, p_values)):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                       f'{p_val:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.grid(True, alpha=0.3)
    
    def generate_performance_report(self):
        """Generate a text performance report."""
        
        report = []
        report.append("=" * 80)
        report.append("BLE RL SCHEDULER - PERFORMANCE ANALYSIS REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Data file: {self.csv_file}")
        report.append("")
        
        # Basic statistics
        report.append("DATASET OVERVIEW:")
        report.append(f"• Total data points: {len(self.df)}")
        report.append(f"• RL Agent (DEPLOY) points: {len(self.deploy_data)}")
        report.append(f"• Baseline points: {len(self.baseline_data)}")
        report.append(f"• Time span: {self.df['time_min'].max() - self.df['time_min'].min():.1f} minutes")
        report.append("")
        
        # Key findings
        if len(self.baseline_data) > 0:
            deploy_avg_lat = self.deploy_data['avg_latency'].mean()
            baseline_avg_lat = self.baseline_data['avg_latency'].mean()
            latency_improvement = ((baseline_avg_lat - deploy_avg_lat) / baseline_avg_lat) * 100
            
            deploy_throughput = self.deploy_data['throughput'].mean()
            baseline_throughput = self.baseline_data['throughput'].mean()
            throughput_improvement = ((deploy_throughput - baseline_throughput) / baseline_throughput) * 100
            
            report.append("KEY PERFORMANCE FINDINGS:")
            report.append(f"• Average latency improvement: {latency_improvement:.1f}%")
            report.append(f"• Throughput improvement: {throughput_improvement:.1f}%")
            report.append(f"• RL Agent stability: σ={self.deploy_data['avg_latency'].std():.2f}ms")
            report.append(f"• Baseline stability: σ={self.baseline_data['avg_latency'].std():.2f}ms")
        else:
            report.append("KEY PERFORMANCE FINDINGS:")
            report.append("• No baseline data available for comparison")
            report.append(f"• RL Agent average latency: {self.deploy_data['avg_latency'].mean():.2f}ms")
            report.append(f"• RL Agent average throughput: {self.deploy_data['throughput'].mean():.1f} packets/s")
        
        report.append("")
        
        # Device-specific analysis
        report.append("DEVICE-SPECIFIC PERFORMANCE:")
        devices = [('buds_latency', 'Audio Buds'), ('mouse_latency', 'Mouse'), ('kbd_latency', 'Keyboard')]
        
        for metric, device_name in devices:
            if metric in self.deploy_data.columns:
                deploy_val = self.deploy_data[metric].mean()
                if len(self.baseline_data) > 0 and metric in self.baseline_data.columns:
                    baseline_val = self.baseline_data[metric].mean()
                    improvement = ((baseline_val - deploy_val) / baseline_val) * 100
                    report.append(f"• {device_name}: {deploy_val:.1f}ms (vs {baseline_val:.1f}ms baseline, {improvement:+.1f}%)")
                else:
                    report.append(f"• {device_name}: {deploy_val:.1f}ms")
        
        return "\n".join(report)
    
    def save_results(self, output_dir="."):
        """Save all analysis results."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Generate comprehensive plot
        fig = self.plot_comprehensive_analysis()
        plot_filename = f"ble_rl_comprehensive_analysis_{timestamp}.png"
        plot_path = os.path.join(output_dir, plot_filename)
        fig.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close(fig)
        
        # Generate and save report
        report = self.generate_performance_report()
        report_filename = f"ble_rl_performance_report_{timestamp}.txt"
        report_path = os.path.join(output_dir, report_filename)
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        # Generate summary statistics
        summary_stats = self.generate_summary_statistics()
        
        print(f"\n✅ Analysis complete! Files saved:")
        print(f"📊 Comprehensive plot: {plot_filename}")
        print(f"📄 Performance report: {report_filename}")
        
        return plot_path, report_path


def main():
    """Main analysis function."""
    
    # CSV file path
    csv_file = "ble_rl_results_20260217_224742.csv"
    
    if not os.path.exists(csv_file):
        print(f"❌ Error: Could not find data file '{csv_file}'")
        print("Please ensure the CSV file is in the current directory.")
        return
    
    # Create analyzer and run analysis
    analyzer = BLEAnalyzer(csv_file)
    
    # Generate summary statistics
    summary_stats = analyzer.generate_summary_statistics()
    
    # Save results
    plot_path, report_path = analyzer.save_results()
    
    # Display final summary
    print("\n" + "="*80)
    print("🎉 ANALYSIS SUMMARY")
    print("="*80)
    print(f"✅ Data processed: {len(analyzer.df)} records")
    print(f"📈 Visualizations created: 9 different plots")
    print(f"📊 Statistical tests performed: t-tests for key metrics")
    print(f"💾 Results saved to current directory")
    

if __name__ == "__main__":
    main()