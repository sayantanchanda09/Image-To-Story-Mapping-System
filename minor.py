import os
import re
import cv2
import json
import random
import math
import pickle5 as pickle
import requests
import traceback
import numpy as np
import pandas as pd
import seaborn as sns
import nltk
import matplotlib.ticker as pltk
import matplotlib.pyplot as plt
from enum import Enum
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
from IPython.display import clear_output
from sentence_transformers import SentenceTransformer, util

# Load the SentenceTransformer model
model = SentenceTransformer('distilbert-base-nli-stsb-mean-tokens')
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
stop_words = stopwords.words('english')

class plot(Enum):
    bar='Bar Plot'
    count='Count Plot'
    box='Box Plot'
    boxen='Boxen Plot'
    violin='Violin Plot'
    swarm='Swarm Plot'
    boxswarm='Box-Swarm Plot'
    heatmap='Heatmap'
    line='Line Plot'

sns.set(style="whitegrid")
sns.set_context("paper", font_scale=1.2, rc={"grid.linewidth": 0.6})

def create_range(value, min_value, lower_range, interval):
    value_range = (value - lower_range) / interval
    return round(min_value + ((math.floor(value_range) + 1) * interval), 2)

def plot_graph(plot_type, plot_title, plot_data, groupby_col=None, attribute_col=None, category_col=None, span=10, width=8, height=6):
    data = plot_data.copy()
    plot_size = (width, height)
    figure = plt.figure(1, plot_size)
    plt.title(plot_title)
    if groupby_col is not None:
        if (data[groupby_col].dtype == np.int64 or data[groupby_col].dtype == np.float64) and span:
            min_value = data[groupby_col].min()
            if min_value <= 10:
                min_value = 0
            max_value = data[groupby_col].max()
            lower_range = math.floor(min_value / 10) * 10
            upper_range = math.ceil(max_value / 10) * 10
            multiplier = len(str(int((upper_range - lower_range) / span))) - 1
            multiplier = 1 if multiplier == 0 else 10 * multiplier
            interval = int(int((upper_range - lower_range) / span) / multiplier) * multiplier
            data[groupby_col] = data[groupby_col].apply(lambda x: create_range(x, min_value, lower_range, interval))
        if attribute_col is None:
            data['count'] = 1
            data = data.groupby(groupby_col)[['count']].sum().reset_index()
            if data[groupby_col].dtype != np.int64 and data[groupby_col].dtype != np.float64:
                data = data.sort_values(by='count', ascending=False)[:span]
            attribute_col = 'count'
    plot_funcs = {
        plot.bar: sns.barplot,
        plot.count: sns.countplot,
        plot.box: sns.boxplot,
        plot.boxen: sns.boxenplot,
        plot.violin: sns.violinplot,
        plot.swarm: sns.swarmplot,
        plot.boxswarm: lambda **kwargs: (sns.boxplot(**kwargs), sns.swarmplot(color=".2", **kwargs)),
        plot.heatmap: lambda **kwargs: sns.heatmap(round(data.corr(), 2), annot=True, linewidths=.1),
        plot.line: sns.lineplot,
    }
    sns_plot = plot_funcs.get(plot_type, sns.barplot)(x=groupby_col, y=attribute_col, hue=category_col, data=data)
    if groupby_col is not None:
        rotation = 60 if span > 15 and span < 30 else (90 if span >= 30 else 0)
        sns_plot.set_xticklabels(sns_plot.get_xticklabels(), rotation=rotation)
    plt.show()

def show_image(image_path):
    try:
        image = cv2.imread(image_path)
        plt.imshow(image)
        plt.show()
    except:
        traceback.print_exc()

def get_dense_captions(image_path):
    resp = {}
    try:
        print('Running DenseCap model for', image_path)
        resp = requests.post("https://api.deepai.org/api/densecap", files={'image': open(image_path, 'rb')}, 
                             headers={'api-key': 'c9ec202a-1b25-4df6-a2dd-6637f2097252'})
    except:
        print('ERROR : DenseCap Request')
        traceback.print_exc()
    finally:
        return resp.json()

def process_image(dense_caption_data_path, image_path, use_triads):
    image_info = []
    text_info = []
    try:
        if os.path.exists(image_path):
            image_description_path = os.path.join(dense_caption_data_path, os.path.splitext(os.path.split(image_path)[1])[0] + '.pkl')
            if os.path.exists(image_description_path):
                with open(image_description_path, 'rb') as handle:
                    image_info = pickle.load(handle)
            else:
                dense_captions = get_dense_captions(image_path)
                detected_captions = set(caption['caption'] for caption in dense_captions['output']['captions'])
                image_info = [caption for caption in detected_captions if caption.strip() != '']
                with open(image_description_path, 'wb') as handle:
                    pickle.dump(image_info, handle, protocol=pickle.HIGHEST_PROTOCOL)
            text_info = image_info if not use_triads else [re.sub('\s+', ' ', cap.strip()) for cap in image_info]
        else:
            print('File not found :', image_path)
    except:
        traceback.print_exc()
    finally:
        return text_info
