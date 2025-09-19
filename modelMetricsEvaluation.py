import joblib as jb
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import matplotlib.pyplot as plt

#leitura dos conjuntos de teste
pnad_x_test = pd.read_csv('pnad_x_test.csv')
pnad_y_test = pd.read_csv('pnad_y_test.csv')

#carregar modelo
model_jb = jb.load(filename='RFModelN.joblib')

#cria e reporta dicionário com as métricas do modelo
def report_metrics(x_test=None, y_test=None, model=None, show_confusion_matrix=False):
    c_report = classification_report(y_true=y_test, y_pred=model.predict(x_test))
    
    if show_confusion_matrix:
        c_matrix = confusion_matrix(y_true=y_test, y_pred=model.predict(x_test))
        ConfusionMatrixDisplay(c_matrix).plot()
        plt.show()

    return c_report

cr = report_metrics(x_test=pnad_x_test, y_test=pnad_y_test, model=model_jb)

print(cr)



