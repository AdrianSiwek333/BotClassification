## Klasyfikacja użytkowników i botów

### Cel projektu

Celem projektu jest przeprowadzenie klasyfikacji kont użytkowników platformy vk.com w celu odróżnienia kont autentycznych od botów za pomocą metod uczenia maszynowego. 

## Wymagania dotyczące danych

- Zbiór danych musi zawierać:
  - Minimum 10 zmiennych objaśniających (cech)
  - Zarówno zmienne kategoryczne, jak i ciągłe
  - Minimalna liczba obserwacji: 1000
- Źródła danych:
  - Własne zbiory danych
  - Publicznie dostępne repozytoria (np. Kaggle, UCI ML Repository)
  - API z danymi
- Problem musi być jednoznacznie zdefiniowany jako:
  - Klasyfikacja (binarna lub wieloklasowa) lub Regresja
 
## Wymagania techniczne
- Jakość kodu:
  - Czytelność i odpowiednie formatowanie kodu
  - Zgodność ze standardem PEP 8
  - Logiczny podział na sekcje
  - Komentarze wyjaśniające kluczowe fragmenty kodu
  
- Wykorzystane biblioteki (minimalny zakres):
  - NumPy i Pandas - przetwarzanie danych
  - Matplotlib/Seaborn - wizualizacja danych
  - Scikit-learn - budowa modeli i tworzenie pipeline'ów danych
 
## Technologie

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-blue?logo=numpy)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-green?logo=plotly)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Viz-9cf)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

## Struktura projektu

## 1. Wprowadzenie
  - Przedmiot oraz cel i zakres badania
    
## 2. Eksploracja i analiza danych
  - Opis zbioru danych/zmiennych
  - Analiza wartości brakujących
  - Konstrukcja nowych cech
  - Czyszczenie i kodowanie danych 
  - Analiza statystyczna zmiennych 
    
## 3. Przetwarzanie danych
  - Podział na zbiór uczący i walidacyjny
  - Badanie korelacji zmiennych 
  - Skalowanie 
  - Wybór cech 
    
## 4. Stworzenie modeli
  - Wybór modeli
  - Ocena skuteczności modeli, walidacja krzyżowa
  - Porównanie wyników na zbiorze uczącym i walidacyjnym
    
## 5. Podsumowanie wyników i wnioski
  - Podsumowanie badania i sformułowanie wniosków

## Wyniki 

Wyniki modeli na zbiorze walidacyjnym (30% danych):

| Model                | Trafność | Czułość | Specyficzność | Precyzja | F1 score | AUC   |
|----------------------|----------|---------|---------------|----------|----------|-------|
| Las Losowy           |  0.951   |  0.951  |     0.951     |  0.951   |  0.951   | 0.989 |
| Gradient Boosting    |  0.965   |  0.976  |     0.954     |  0.956   |  0.966   | 0.994 |
| Regresja Logistyczna |  0.937   |  0.945  |     0.929     |  0.931   |  0.938   | 0.979 |


## Zbiór danych znajdziesz [tutaj](http://kaggle.com/datasets/juice0lover/users-vs-bots-classification).
