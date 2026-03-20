import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sns.set_style('whitegrid')

nltk.download('stopwords', quiet=True)

_stop_words = set(stopwords.words('english'))


def clean_text(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in _stop_words]
    return ' '.join(tokens)


def plot_eda(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.countplot(x='sentiment', data=df, ax=axes[0], palette='coolwarm')
    axes[0].set_title('Distribuição das Classes')
    axes[0].set_xlabel('Sentimento')
    axes[0].set_ylabel('Quantidade')
    for p in axes[0].patches:
        axes[0].annotate(
            f'{int(p.get_height()):,}',
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha='center', va='bottom', fontsize=12,
        )

    axes[1].hist(df[df['sentiment'] == 'positive']['review_len'], bins=50, alpha=0.6, label='Positivo', color='steelblue')
    axes[1].hist(df[df['sentiment'] == 'negative']['review_len'], bins=50, alpha=0.6, label='Negativo', color='salmon')
    axes[1].set_title('Distribuição do Tamanho das Reviews')
    axes[1].set_xlabel('Número de Caracteres')
    axes[1].set_ylabel('Frequência')
    axes[1].legend()

    sns.boxplot(x='sentiment', y='review_len', data=df, ax=axes[2], palette='coolwarm')
    axes[2].set_title('Tamanho das Reviews por Sentimento')
    axes[2].set_xlabel('Sentimento')
    axes[2].set_ylabel('Número de Caracteres')

    plt.tight_layout()
    plt.show()


def plot_model_comparison(y_test, y_pred_m1, y_pred_m2,
                          model1_name='Regressão Logística', model2_name='Random Forest'):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    cm_m1 = confusion_matrix(y_test, y_pred_m1)
    sns.heatmap(cm_m1, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Negativo', 'Positivo'], yticklabels=['Negativo', 'Positivo'])
    axes[0].set_title(f'Matriz de Confusão - {model1_name}')
    axes[0].set_xlabel('Predito')
    axes[0].set_ylabel('Real')

    cm_m2 = confusion_matrix(y_test, y_pred_m2)
    sns.heatmap(cm_m2, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
                xticklabels=['Negativo', 'Positivo'], yticklabels=['Negativo', 'Positivo'])
    axes[1].set_title(f'Matriz de Confusão - {model2_name}')
    axes[1].set_xlabel('Predito')
    axes[1].set_ylabel('Real')

    metrics = ['Acurácia', 'F1-Score']
    m1_scores = [accuracy_score(y_test, y_pred_m1), f1_score(y_test, y_pred_m1)]
    m2_scores = [accuracy_score(y_test, y_pred_m2), f1_score(y_test, y_pred_m2)]

    x = np.arange(len(metrics))
    width = 0.3
    bars1 = axes[2].bar(x - width / 2, m1_scores, width, label=model1_name, color='steelblue')
    bars2 = axes[2].bar(x + width / 2, m2_scores, width, label=model2_name, color='coral')

    axes[2].set_ylim(0.8, 1.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metrics)
    axes[2].set_title('Comparação dos Modelos')
    axes[2].set_ylabel('Score')
    axes[2].legend()

    for bar in list(bars1) + list(bars2):
        axes[2].annotate(
            f'{bar.get_height():.3f}',
            (bar.get_x() + bar.get_width() / 2., bar.get_height()),
            ha='center', va='bottom', fontsize=10,
        )

    plt.tight_layout()
    plt.show()


def plot_error_analysis(errors_df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    sns.histplot(errors_df['review_len'], bins=40, kde=True, ax=axes[0], color='salmon')
    axes[0].set_title('Distribuição do Tamanho das Reviews Erradas')
    axes[0].set_xlabel('Número de Caracteres')
    axes[0].set_ylabel('Frequência')

    error_counts = errors_df['error_type'].value_counts()
    axes[1].bar(error_counts.index, error_counts.values, color=['steelblue', 'coral'])
    axes[1].set_title('Tipo de Erro')
    axes[1].set_ylabel('Quantidade')
    for i, v in enumerate(error_counts.values):
        axes[1].annotate(str(v), (i, v), ha='center', va='bottom', fontsize=12)

    plt.tight_layout()
    plt.show()
