# -HR-Attrition-Analysis
This project provides a comprehensive analysis of employee attrition using HR data. It explores workforce demographics, attrition trends, job satisfaction, compensation, tenure, and department-wise turnover. The dashboard helps HR teams identify factors contributing to employee exits and develop effective retention strategies.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class HRAttritionAnalysis:
    def __init__(self, data_path):
        """Initialize the HR Attrition Analysis"""
        self.df = pd.read_csv(data_path)
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        
    def load_data(self):
        """Load and display basic data information"""
        print("Dataset Shape:", self.df.shape)
        print("\nFirst few rows:")
        print(self.df.head())
        print("\nData Info:")
        print(self.df.info())
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
    def exploratory_data_analysis(self):
        """Perform EDA"""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Attrition distribution
        print("\nAttrition Distribution:")
        print(self.df['Attrition'].value_counts())
        print("\nAttrition Percentage:")
        print(self.df['Attrition'].value_counts(normalize=True) * 100)
        
        # Statistical summary
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        # Visualize attrition distribution
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        self.df['Attrition'].value_counts().plot(kind='bar', ax=axes[0], color=['green', 'red'])
        axes[0].set_title('Attrition Count', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Attrition')
        axes[0].set_ylabel('Count')
        axes[0].set_xticklabels(['No', 'Yes'], rotation=0)
        
        # Pie chart
        self.df['Attrition'].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', colors=['green', 'red'])
        axes[1].set_title('Attrition Distribution', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('')
        
        plt.tight_layout()
        plt.savefig('attrition_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_numerical_features(self):
        """Analyze numerical features vs attrition"""
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        fig, axes = plt.subplots(3, 3, figsize=(16, 12))
        axes = axes.ravel()
        
        for idx, col in enumerate(numerical_cols[:9*
