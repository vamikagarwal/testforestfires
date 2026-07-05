from flask import Flask,request,jsonify,render_template
import pickle 
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


application=Flask(__name__)
app=application

##import ridge regressor and standard scaler
ridge_model=pickle.load(open('AlgerianFoorest/Ridge_Lassso_Elastic_Regression_Practicals/ridge.pkl','rb'))
standard_scalar=pickle.load(open('AlgerianFoorest/Ridge_Lassso_Elastic_Regression_Practicals/scaler.pkl','rb'))

@application.route("/")
def index():
    return render_template('index.html')

@application.route('/predictdata',methods=['GET','POST'])
def predict_datapoints():
    if request.method=='POST':
        temperature=float(request.form.get('Temperature'))
        RH=float(request.form.get('RH'))
        Ws=float(request.form.get('Ws'))
        rain=float(request.form.get('rain'))
        FFMC=float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        ISI=float(request.form.get('ISI'))
        Classes=float(request.form.get('Classes'))
        Region=float(request.form.get('Region'))
        
        new_data_scale=standard_scalar.transform([[temperature,RH,Ws,rain,FFMC,DMC,ISI,Classes,Region]])
        new_pred=ridge_model.predict(new_data_scale)

        return render_template('home.html',result=new_pred[0])


    else:
        return render_template('home.html')


if __name__=="__main__":
    app.run(host="0.0.0.0",debug=True)