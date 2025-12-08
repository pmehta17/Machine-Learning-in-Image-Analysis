"""
Visualization script for Problem Set 3
Creates plots to visualize the MNIST data and classification results
"""

import numpy as np
import matplotlib.pyplot as plt
from ps3_solution import load_data, filter_digits, add_intercept, BayesianLogisticRegression
import matplotlib.patches as mpatches

def visualize_digits():
    """Visualize sample digits from each class"""
    # Load data
    X_train, y_train, X_test, y_test = load_data()
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    fig.suptitle('Sample MNIST Digits', fontsize=16)
    
    for digit in range(10):
        # Find first occurrence of this digit
        idx = np.where(y_train == digit)[0][0]
        
        # Reshape to 28x28 image
        img = X_train[idx].reshape(28, 28)
        
        # Plot
        row = digit // 5
        col = digit % 5
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'Digit {digit}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/sample_digits.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("Sample digits saved to sample_digits.png")


def visualize_classification_boundary(digit1=0, digit2=1):
    """Visualize decision boundary for two digits using first two principal components"""
    from sklearn.decomposition import PCA
    
    # Load and filter data
    X_train, y_train, X_test, y_test = load_data()
    X_train_filtered, y_train_filtered = filter_digits(X_train, y_train, digit1, digit2)
    X_test_filtered, y_test_filtered = filter_digits(X_test, y_test, digit1, digit2)
    
    # Apply PCA to reduce to 2D for visualization
    pca = PCA(n_components=2)
    X_train_2d = pca.fit_transform(X_train_filtered)
    X_test_2d = pca.transform(X_test_filtered)
    
    # Add intercept
    X_train_with_intercept = add_intercept(X_train_2d)
    X_test_with_intercept = add_intercept(X_test_2d)
    
    # Train model
    model = BayesianLogisticRegression(sigma=5.0)
    model.fit(X_train_with_intercept, y_train_filtered)
    
    # Create mesh for decision boundary
    h = 0.02
    x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
    y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # Predict on mesh
    mesh_data = np.c_[xx.ravel(), yy.ravel()]
    mesh_with_intercept = add_intercept(mesh_data)
    Z = model.predict_proba(mesh_with_intercept)
    Z = Z.reshape(xx.shape)
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu', levels=[0, 0.5, 1])
    plt.colorbar(label='P(y=1)')
    
    # Plot training points
    scatter1 = plt.scatter(X_train_2d[y_train_filtered == 0, 0], 
                          X_train_2d[y_train_filtered == 0, 1], 
                          c='blue', marker='o', s=50, alpha=0.7, 
                          edgecolors='black', linewidth=1,
                          label=f'Digit {digit1} (train)')
    scatter2 = plt.scatter(X_train_2d[y_train_filtered == 1, 0], 
                          X_train_2d[y_train_filtered == 1, 1], 
                          c='red', marker='o', s=50, alpha=0.7,
                          edgecolors='black', linewidth=1,
                          label=f'Digit {digit2} (train)')
    
    # Plot test points
    plt.scatter(X_test_2d[y_test_filtered == 0, 0], 
               X_test_2d[y_test_filtered == 0, 1], 
               c='blue', marker='^', s=30, alpha=0.5,
               label=f'Digit {digit1} (test)')
    plt.scatter(X_test_2d[y_test_filtered == 1, 0], 
               X_test_2d[y_test_filtered == 1, 1], 
               c='red', marker='^', s=30, alpha=0.5,
               label=f'Digit {digit2} (test)')
    
    plt.xlabel(f'First Principal Component\n({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'Second Principal Component\n({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title(f'Bayesian Logistic Regression Decision Boundary\n{digit1} vs {digit2} (σ=5.0)')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    # Add accuracy text
    train_acc = model.score(X_train_with_intercept, y_train_filtered)
    test_acc = model.score(X_test_with_intercept, y_test_filtered)
    plt.text(0.02, 0.98, f'Train Acc: {train_acc:.2%}\nTest Acc: {test_acc:.2%}', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'/mnt/user-data/outputs/decision_boundary_{digit1}vs{digit2}.png', dpi=100, bbox_inches='tight')
    plt.show()
    print(f"Decision boundary plot saved to decision_boundary_{digit1}vs{digit2}.png")


def plot_sigma_performance():
    """Plot how performance varies with sigma"""
    # Load data
    X_train, y_train, X_test, y_test = load_data()
    
    sigma_values = np.logspace(-1, 2, 20)  # From 0.1 to 100
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, (digit1, digit2) in enumerate([(0, 1), (6, 8)]):
        # Filter data
        X_train_filtered, y_train_filtered = filter_digits(X_train, y_train, digit1, digit2)
        X_test_filtered, y_test_filtered = filter_digits(X_test, y_test, digit1, digit2)
        
        # Add intercept
        X_train_filtered = add_intercept(X_train_filtered)
        X_test_filtered = add_intercept(X_test_filtered)
        
        train_accs = []
        test_accs = []
        
        for sigma in sigma_values:
            model = BayesianLogisticRegression(sigma=sigma)
            model.fit(X_train_filtered, y_train_filtered)
            
            train_acc = model.score(X_train_filtered, y_train_filtered)
            test_acc = model.score(X_test_filtered, y_test_filtered)
            
            train_accs.append(train_acc)
            test_accs.append(test_acc)
        
        # Plot
        ax = axes[idx]
        ax.semilogx(sigma_values, train_accs, 'b-', label='Train', linewidth=2, marker='o')
        ax.semilogx(sigma_values, test_accs, 'r--', label='Test', linewidth=2, marker='s')
        ax.set_xlabel('σ (Prior Standard Deviation)', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title(f'Digits {digit1} vs {digit2}', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim([0.45, 1.05])
        
        # Mark best sigma
        best_idx = np.argmax(test_accs)
        ax.axvline(sigma_values[best_idx], color='green', linestyle=':', alpha=0.7)
        ax.text(sigma_values[best_idx], 0.5, f'  Best σ={sigma_values[best_idx]:.1f}', 
               rotation=90, verticalalignment='bottom', color='green')
    
    plt.suptitle('Effect of Prior Regularization (σ) on Classification Performance', fontsize=16)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/sigma_performance.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("Sigma performance plot saved to sigma_performance.png")


def plot_pca_analysis():
    """Analyze PCA components and their effect"""
    # Load data
    X_train, y_train, X_test, y_test = load_data()
    X_train_filtered, y_train_filtered = filter_digits(X_train, y_train, 0, 1)
    
    from sklearn.decomposition import PCA
    
    # Full PCA
    pca_full = PCA()
    pca_full.fit(X_train_filtered)
    
    # Plot explained variance
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Individual explained variance
    ax = axes[0]
    ax.plot(range(1, 51), pca_full.explained_variance_ratio_[:50], 'b-', linewidth=2)
    ax.set_xlabel('Component Number')
    ax.set_ylabel('Explained Variance Ratio')
    ax.set_title('Individual Component Variance')
    ax.grid(True, alpha=0.3)
    ax.axvline(10, color='red', linestyle='--', alpha=0.5, label='PC=10')
    ax.axvline(20, color='orange', linestyle='--', alpha=0.5, label='PC=20')
    ax.axvline(30, color='green', linestyle='--', alpha=0.5, label='PC=30')
    ax.legend()
    
    # Cumulative explained variance
    ax = axes[1]
    cumsum = np.cumsum(pca_full.explained_variance_ratio_)
    ax.plot(range(1, 101), cumsum[:100], 'g-', linewidth=2)
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Explained Variance')
    ax.set_title('Cumulative Variance Explained')
    ax.grid(True, alpha=0.3)
    ax.axhline(0.75, color='red', linestyle='--', alpha=0.5)
    ax.axhline(0.875, color='orange', linestyle='--', alpha=0.5)
    ax.axhline(0.929, color='green', linestyle='--', alpha=0.5)
    ax.text(80, 0.76, '75% (PC=10)', color='red')
    ax.text(80, 0.885, '87.5% (PC=20)', color='orange')
    ax.text(80, 0.94, '92.9% (PC=30)', color='green')
    
    # Visualize first few principal components
    ax = axes[2]
    n_components_show = 6
    for i in range(n_components_show):
        component = pca_full.components_[i].reshape(28, 28)
        ax_sub = plt.subplot(1, 6, i+1)
        ax_sub.imshow(component, cmap='RdBu_r')
        ax_sub.set_title(f'PC{i+1}', fontsize=8)
        ax_sub.axis('off')
    
    axes[2].set_visible(False)  # Hide the original third subplot
    
    plt.suptitle('PCA Analysis for MNIST Digits 0 vs 1', fontsize=16)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/pca_analysis.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("PCA analysis plot saved to pca_analysis.png")


if __name__ == "__main__":
    print("Generating visualizations...")
    
    # Generate all visualizations
    visualize_digits()
    print()
    
    visualize_classification_boundary(0, 1)
    print()
    
    visualize_classification_boundary(6, 8)
    print()
    
    plot_sigma_performance()
    print()
    
    plot_pca_analysis()
    
    print("\nAll visualizations complete!")
