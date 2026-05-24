"""
Validation report generator with metrics visualization.

This module provides tools for generating comprehensive validation reports
with metrics visualization and summary statistics.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from tornado_detection.validation.validator import AggregatedValidationResults, ValidationResult


class ValidationReportGenerator:
    """
    Generate comprehensive validation reports with visualizations.
    
    Creates reports with detection performance metrics, timing analysis,
    and false-positive rate visualizations.
    """
    
    def __init__(self, results: AggregatedValidationResults):
        """
        Initialize the report generator.
        
        Args:
            results: Aggregated validation results
        """
        self.results = results
        self.figures: List[plt.Figure] = []
    
    def generate_summary_report(self) -> Dict:
        """
        Generate a comprehensive summary report.
        
        Returns:
            Dictionary with all summary statistics and metrics
        """
        summary = self.results.to_dict()
        
        # Add metadata
        summary["report_metadata"] = {
            "generated_at": datetime.now().isoformat(),
            "total_events_analyzed": self.results.total_events,
        }
        
        return summary
    
    def create_performance_plot(self, output_path: Optional[Union[str, Path]] = None) -> plt.Figure:
        """
        Create a performance metrics visualization.
        
        Args:
            output_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Tornado Detection Performance Metrics", fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        ax1 = axes[0, 0]
        tp = self.results.true_positives
        tn = self.results.true_negatives
        fp = self.results.false_positives
        fn = self.results.false_negatives
        
        confusion_data = [[tp, fn], [fp, tn]]
        labels = [['TP', 'FN'], ['FP', 'TN']]
        
        im = ax1.imshow(confusion_data, cmap='Blues', aspect='auto')
        for i in range(2):
            for j in range(2):
                text = ax1.text(j, i, labels[i][j], ha='center', va='center', 
                              color='white', fontsize=20, fontweight='bold')
        
        ax1.set_xticks([0, 1])
        ax1.set_yticks([0, 1])
        ax1.set_xticklabels(['Detected', 'Not Detected'])
        ax1.set_yticklabels(['Tornadic', 'Non-Tornadic'])
        ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Prediction', fontsize=10)
        ax1.set_ylabel('Ground Truth', fontsize=10)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax1)
        cbar.set_label('Count', fontsize=10)
        
        # 2. Detection Rates
        ax2 = axes[0, 1]
        rates = [
            ('Detection Rate', self.results.detection_rate * 100),
            ('False Positive Rate', self.results.false_positive_rate * 100),
            ('Specificity', self.results.specificity * 100),
            ('Accuracy', self.results.accuracy * 100),
        ]
        
        labels = [r[0] for r in rates]
        values = [r[1] for r in rates]
        colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6']
        
        bars = ax2.bar(labels, values, color=colors, alpha=0.8)
        ax2.set_ylabel('Percentage (%)', fontsize=10)
        ax2.set_title('Detection Performance', fontsize=12, fontweight='bold')
        ax2.set_ylim(0, 100)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{value:.1f}%', ha='center', fontsize=10, fontweight='bold')
        
        # 3. Event Distribution
        ax3 = axes[1, 0]
        event_types = ['Tornadic', 'Non-Tornadic']
        counts = [self.results.tornadic_events, self.results.non_tornadic_events]
        colors = ['#e74c3c', '#3498db']
        
        wedges, texts, autotexts = ax3.pie(counts, labels=event_types, autopct='%1.1f%%',
                                          colors=colors, startangle=90, explode=(0.05, 0.05))
        ax3.set_title('Event Distribution', fontsize=12, fontweight='bold')
        
        # 4. Timing Statistics
        ax4 = axes[1, 1]
        timing_data = [
            ('Time to Detection\n(min)', self.results.mean_time_to_detection),
            ('Lead Time\n(min)', self.results.mean_lead_time),
            ('Scans Before\nDetection', self.results.mean_scans_before_detection),
        ]
        
        labels = [t[0] for t in timing_data]
        values = [t[1] for t in timing_data if t[1] is not None]
        valid_labels = [l for l, v in zip(labels, timing_data) if v[1] is not None]
        
        if values:
            bars = ax4.bar(valid_labels, values, color='#27ae60', alpha=0.8)
            ax4.set_ylabel('Value', fontsize=10)
            ax4.set_title('Timing Statistics', fontsize=12, fontweight='bold')
            ax4.tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, value in zip(bars, values):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{value:.1f}', ha='center', fontsize=10, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'No timing data available', ha='center', va='center',
                    fontsize=12, style='italic', transform=ax4.transAxes)
            ax4.set_title('Timing Statistics', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        self.figures.append(fig)
        
        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def create_lead_time_plot(self, output_path: Optional[Union[str, Path]] = None) -> plt.Figure:
        """
        Create a lead time analysis visualization.
        
        Args:
            output_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Lead Time Analysis', fontsize=16, fontweight='bold')
        
        lead_times = [
            ('Debris Signature\nLead Time', self.results.mean_debris_lead_time),
            ('TVS Lead Time', self.results.mean_tvs_lead_time),
            ('Any Signature\nLead Time', self.results.mean_signature_lead_time),
        ]
        
        valid_leads = [(label, value) for label, value in lead_times if value is not None]
        
        if valid_leads:
            labels = [l[0] for l in valid_leads]
            values = [l[1] for l in valid_leads]
            colors = ['#e74c3c', '#3498db', '#27ae60']
            
            bars = ax.bar(labels, values, color=colors, alpha=0.8)
            ax.set_ylabel('Lead Time (minutes)', fontsize=12)
            ax.set_title('Average Lead Time by Detection Type', fontsize=14, fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            ax.axhline(y=0, color='black', linewidth=0.8)
            
            # Add value labels
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                       f'{value:.1f} min', ha='center', fontsize=11, fontweight='bold')
        else:
            ax.text(0.5, 0.5, 'No lead time data available', ha='center', va='center',
                   fontsize=14, style='italic')
            ax.set_title('Lead Time Analysis', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        self.figures.append(fig)
        
        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def create_individual_results_plot(self, output_path: Optional[Union[str, Path]] = None) -> plt.Figure:
        """
        Create a visualization of individual event results.
        
        Args:
            output_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        fig.suptitle('Individual Event Detection Results', fontsize=16, fontweight='bold')
        
        # Prepare data
        tornadic_results = [r for r in self.results.individual_results if r.is_tornadic]
        non_tornadic_results = [r for r in self.results.individual_results if not r.is_tornadic]
        
        # Create scatter plot
        x_tornadic = range(len(tornadic_results))
        x_non_tornadic = range(len(non_tornadic_results))
        
        y_tornadic = [r.max_probability or 0 for r in tornadic_results]
        y_non_tornadic = [r.max_probability or 0 for r in non_tornadic_results]
        
        # Plot tornadic events
        if tornadic_results:
            detected = [y for i, y in enumerate(y_tornadic) if tornadic_results[i].detected]
            undetected = [y for i, y in enumerate(y_tornadic) if not tornadic_results[i].detected]
            
            ax.scatter(x_tornadic, y_tornadic, c='red', marker='o', s=100, 
                      label='Tornadic Events', alpha=0.7, edgecolors='darkred')
        
        # Plot non-tornadic events
        if non_tornadic_results:
            ax.scatter(x_non_tornadic, y_non_tornadic, c='blue', marker='s', s=80,
                      label='Non-Tornadic Events', alpha=0.7, edgecolors='darkblue')
        
        # Add detection threshold line
        ax.axhline(y=0.5, color='black', linestyle='--', linewidth=2, label='Detection Threshold (0.5)')
        
        ax.set_xlabel('Event Index', fontsize=12)
        ax.set_ylabel('Maximum Probability', fontsize=12)
        ax.set_title('Detection Probability by Event', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.figures.append(fig)
        
        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def generate_full_report(
        self,
        output_dir: Union[str, Path],
        include_plots: bool = True,
    ) -> Path:
        """
        Generate a complete validation report with all visualizations.
        
        Args:
            output_dir: Directory to save report files
            include_plots: Whether to include visualization plots
            
        Returns:
            Path to the generated report JSON file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate summary report
        summary = self.generate_summary_report()
        report_path = output_dir / "validation_report.json"
        with open(report_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        # Generate plots
        if include_plots:
            # Performance plot
            perf_path = output_dir / "performance_metrics.png"
            self.create_performance_plot(perf_path)
            
            # Lead time plot
            lead_path = output_dir / "lead_time_analysis.png"
            self.create_lead_time_plot(lead_path)
            
            # Individual results plot
            ind_path = output_dir / "individual_results.png"
            self.create_individual_results_plot(ind_path)
            
            # Save all figures
            combined_path = output_dir / "all_figures.png"
            if self.figures:
                # Create a grid of all figures
                n = len(self.figures)
                cols = 2
                rows = (n + 1) // 2
                fig_combined, axes = plt.subplots(rows, cols, figsize=(14 * cols, 10 * rows))
                if n == 1:
                    axes = [[axes]]
                elif rows == 1:
                    axes = [axes]
                elif cols == 1:
                    axes = [[ax] for ax in axes]
                
                for idx, fig in enumerate(self.figures):
                    row = idx // cols
                    col = idx % cols
                    axes[row, col].imshow(fig.canvas.draw_to_buffer())
                    axes[row, col].axis('off')
                
                fig_combined.tight_layout()
                fig_combined.savefig(combined_path, dpi=150, bbox_inches='tight')
                plt.close(fig_combined)
        
        return report_path
    
    def print_summary(self) -> None:
        """Print a text summary of validation results."""
        print("\n" + "="*60)
        print("VALIDATION SUMMARY")
        print("="*60)
        
        print(f"\nTotal Events Analyzed: {self.results.total_events}")
        print(f"  - Tornadic Events: {self.results.tornadic_events}")
        print(f"  - Non-Tornadic Events: {self.results.non_tornadic_events}")
        
        print(f"\nDetection Performance:")
        print(f"  - True Positives: {self.results.true_positives}")
        print(f"  - True Negatives: {self.results.true_negatives}")
        print(f"  - False Positives: {self.results.false_positives}")
        print(f"  - False Negatives: {self.results.false_negatives}")
        
        print(f"\nRates:")
        print(f"  - Detection Rate: {self.results.detection_rate*100:.1f}%")
        print(f"  - False Positive Rate: {self.results.false_positive_rate*100:.1f}%")
        print(f"  - Specificity: {self.results.specificity*100:.1f}%")
        print(f"  - Accuracy: {self.results.accuracy*100:.1f}%")
        
        if self.results.mean_time_to_detection is not None:
            print(f"\nTiming Statistics:")
            print(f"  - Mean Time to Detection: {self.results.mean_time_to_detection:.1f} min")
            print(f"  - Mean Lead Time: {self.results.mean_lead_time:.1f} min")
            print(f"  - Mean Scans Before Detection: {self.results.mean_scans_before_detection:.1f}")
        
        if self.results.mean_debris_lead_time is not None:
            print(f"\nLead Time by Signature Type:")
            print(f"  - Debris Signature: {self.results.mean_debris_lead_time:.1f} min")
            print(f"  - TVS: {self.results.mean_tvs_lead_time:.1f} min")
            print(f"  - Any Signature: {self.results.mean_signature_lead_time:.1f} min")
        
        print("\n" + "="*60 + "\n")
