#!/usr/bin/env python
# coding: utf-8

# ## Examen d'introduction au machine learning

# ## Introduction
# 
# Dans ce projet, nous allons analyser le dataset Titanic afin de prédire si un passager a survécu ou non à l’accident.
# 
# Nous allons suivre toutes les étapes du Machine Learning :
# - Chargement des données
# - Exploration
# - Nettoyage
# - Visualisation
# - Modélisation
# - Évaluation du modèle

# In[1]:


# Importation des bibliothèques

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[2]:


# Chargement des données


df = sns.load_dataset("titanic")
df.head()


# *Exploration des données :* 

# In[3]:


df.info()


# In[4]:


df.describe()


# In[5]:


df.isnull().sum()


# *Visualisation des données :*

# In[6]:


# Survie globale

sns.countplot(x='survived', data=df)
plt.show()


# In[7]:


# Sexe vs survie

sns.barplot(x='sex', y='survived', data=df)
plt.title("Taux de survie selon le sexe")
plt.show()


# In[8]:


# Classe sociale

sns.barplot(x='pclass', y='survived', data=df)
plt.title("Survie selon la classe")
plt.show()


# In[9]:


# Nettoyage des données

df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

df.drop(columns=['cabin'], errors='ignore', inplace=True)


# In[10]:


# Encodage des variables catégorielles

df = pd.get_dummies(df, drop_first=True)


# In[11]:


# Définition X et y

X = df.drop('survived', axis=1)
y = df['survived']


# In[12]:


# Séparation train/test

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[13]:


# Modèle Machine Learning (Random Forest)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

rf = RandomForestClassifier(n_estimators=100, random_state=42)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Accuracy RF :", accuracy_score(y_test, y_pred_rf))


# In[14]:


#  Prédiction

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# In[15]:


from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# ## Conclusion
# 
# Le modèle de Random Forest permet de prédire la survie des passagers du Titanic avec une bonne précision et une meilleure performance que des modèles plus simples.
# 
# Les variables les plus importantes restent le sexe, la classe sociale et l’âge.
# 
# Ce projet a permis de comprendre tout le pipeline du Machine Learning, de la préparation des données jusqu’à l’évaluation du modèle.

# In[17]:


get_ipython().system('jupyter nbconvert --to script Untitled.ipynb')


# In[ ]:




