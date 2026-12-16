from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import numpy as np

class ModelEvaluation:
    def __init__(self):
        self.MSE = None
        self.MAE = None
        self.RMSE = None
        self.R2_SCORE = None

    def evalute(self,y_true,y_pred):
        self.MSE = mean_squared_error(y_true,y_pred)
        self.MAE = mean_absolute_error(y_true,y_pred)
        self.RMSE = float(np.sqrt(self.MSE))
        self.R2_SCORE = r2_score(y_true,y_pred)

        return {
            "MSE":self.MSE,
            "MAE":self.MAE,
            "RMSE":self.RMSE,
            "R2_SCORE":self.R2_SCORE
        }
