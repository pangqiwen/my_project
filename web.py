import os
from flask import Flask, session, g, redirect, url_for, \
                  render_template, flash, Blueprint, current_app, abort
from flask_bootstrap import Bootstrap
from datetime import datetime, timedelta
import ujson

from flask import Flask, render_template, request, redirect, url_for, make_response, jsonify, send_file
from werkzeug.utils import secure_filename
from flask_socketio import SocketIO
from flask import render_template, url_for
import os
import cv2
import time
import csv

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import skimage.io as io
import glob
import threading

from H.Load_Fit_Predict import predict as h_classify
from HR.train import hr_classify
from M.test import segment,demo
from SD.train import sd_classify

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

app = Flask(__name__, static_folder='static')

heart_1 = 'N'
heart_2 = 'N'
skin_1 = 'N'
skin_2 = 'N'
heart = 'U'
skin = 'U'

check_thread = None


@app.route('/predict')
def predict():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    basepath = os.path.dirname(__file__)
    global is_running, check_thread
    if check_thread is None:
        prompt = os.path.join(basepath, "static/prompt.txt")
        with open(prompt, "w") as file:
            file.write("No CSV files found.")
        check_thread = threading.Thread(target=updata_1)
        is_running = True
        check_thread.start()
    elif not is_running:
        is_running = True
    # heart_1 = 'N'
    # heart_2 = 'N'
    # skin_1 = 'N'
    # skin_2 = 'N'
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/e_predict')
def e_predict():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    basepath = os.path.dirname(__file__)
    global is_running, check_thread
    if check_thread is None:
        prompt = os.path.join(basepath, "static/prompt.txt")
        with open(prompt, "w") as file:
            file.write("No CSV files found.")
        check_thread = threading.Thread(target=updata_1)
        is_running = True
        check_thread.start()
    elif not is_running:
        is_running = True
    # heart_1 = 'N'
    # heart_2 = 'N'
    # skin_1 = 'N'
    # skin_2 = 'N'
    heart = 'U'
    skin = 'U'
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/homepage')
def homepage():
    global is_running, heart, skin
    if is_running:
        # 停止检测线程
        is_running = False
    return render_template('predict.html', skin_1=skin_1, skin_2=skin_2)

@app.route('/')
def index():

    return render_template('index.html')

# 设置允许的文件格式
ALLOWED_Data = set(['csv', 'CSV', 'xlsx'])
ALLOWED_Image = set(['png', 'jpg', 'JPG', 'PNG', 'bmp'])

app.send_file_max_age_default = timedelta(seconds=1)


def allowed_data(filename):
    return '.' in filename and filename.rsplit('.', 1)[1] in ALLOWED_Data


def allowed_image(filename):
    return '.' in filename and filename.rsplit('.', 1)[1] in ALLOWED_Image


# filepath1 = ''
# filepath2 = ''
is_running = False
current_csv = ""


# @app.route('/upload', methods=['POST', 'GET'])
@app.route('/upimage', methods=['POST', 'GET'])  # 添加路由  上传图片
def upimage():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    if request.method == 'POST':
        f = request.files['file']
        if not (f and allowed_image(f.filename)):
            return jsonify({"error": 1001, "msg": "请检查上传的图片类型，仅限于png、PNG、jpg、JPG、bmp"})

        # details=get_details()
        user_input = request.form.get("name")
        basepath = os.path.dirname(__file__)  # 当前文件所在路径
        # basepath=os.path.pardir(__file__)
        # upload_path = os.path.join(basepath, 'static')  # 注意：没有的文件夹一定要先创建，不然会提示没有该路径
        # upload_path = os.path.join(basepath, 'static/images',secure_filename(f.filename))  #注意：没有的文件夹一定要先创建，不然会提示没有该路径
        upload_path = os.path.join(basepath, 'static', 'image_3.jpg')   # 注意：没有的文件夹一定要先创建，不然会提示没有该路径
        f.save(upload_path)

        # filepath=upload_path1
        # print(filepath)
        # timestamp = search_records('entries', max(Query().timestamp))
        # print(len('entries'))
        # # timestamp=rec.timestamp
        # print(timestamp)

        # img = cv2.imread(upload_path)
        # cv2.imwrite(os.path.join(basepath, 'static', 'test1.jpg'), img)

        # return send_file(upload_path, mimetype="image/jpeg")
        skin_1 = 'Y'
        skin_2 = 'N'
        return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)
    # return render_template('predict.html', heart=heart, skin=skin)
    skin_1 = 'N'
    skin_2 = 'N'
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/update')
def update():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


def updata_1():
    global current_csv, heart_1, is_running
    while True:
        while is_running:
            basepath = os.path.dirname(__file__)
            csv_files = glob.glob(os.path.join(basepath, "data/*.csv"))
            prompt = os.path.join(basepath, "static/prompt.txt")
            csv_mod_times = {file: os.path.getmtime(file) for file in csv_files}

            if not csv_mod_times:
                # print("1")
                heart_1 = 'N'
                with open(prompt, "w") as file:
                    file.write("No CSV files found.")
            else:
                # 找到修改时间最新的 CSV 文件
                latest_csv = max(csv_mod_times, key=csv_mod_times.get)
                # if latest_csv != current_csv:
                data = pd.read_csv(latest_csv, header=None)
                y = data.iloc[1:, 0].values.astype(np.float32)  # 将列表转为数组，数据类型为浮点数
                # print("1")
                np.savetxt(basepath + '/static/image_1.csv', y[:10], delimiter=',')
                # print("2")
                xdata = list(range(len(y)))
                plt.plot(xdata, y, 'bo-', label=u'', linewidth=1)
                plt.title("心率数据", size=10)  # 设置表名为“表名”
                # plt.legend()
                plt.xlabel('x', size=10)  # 设置x轴名为“x轴名”
                plt.ylabel('y', size=10)  # 设置y轴名为“y轴名”
                plt.savefig(os.path.join(basepath, 'static', 'image_1.jpg'))
                plt.close()
                heart_1 = 'Y'
                current_csv = latest_csv
                with open(prompt, "w") as file:
                    file.write(f"Latest CSV file: {os.path.basename(latest_csv)}")
            time.sleep(5)


# @app.route('/upload', methods=['POST', 'GET'])
@app.route('/updata_2', methods=['POST', 'GET'])  # 添加路由
def updata_2():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    if request.method == 'POST':
        f = request.files['file']
        # print('22222')
        # print(f and allowed_file(f.filename))
        if not (f and allowed_data(f.filename)):
            return jsonify({"error": 1001, "msg": "请检查上传的数据类型，仅限于csv、xlsx"})

        # details=get_details()
        user_input = request.form.get("name")
        # print(f.filename)
        basepath = os.path.dirname(__file__)  # 当前文件所在路径
        # basepath=os.path.pardir(__file__)
        upload_path = os.path.join(basepath, 'static', f.filename)  # 注意：没有的文件夹一定要先创建，不然会提示没有该路径
        # upload_path = os.path.join(basepath, 'static/images',secure_filename(f.filename))  #注意：没有的文件夹一定要先创建，不然会提示没有该路径
        # upload_path = os.path.join(r'.\static', secure_filename(f.filename))  # 注意：没有的文件夹一定要先创建，不然会提示没有该路径
        # print(upload_path)
        f.save(upload_path)
        # upload_path1 = 'static'+'/'+str(secure_filename(f.filename))

        if f.filename.endswith('.csv'):
            # data = pd.read_csv(f.filename)

            data = pd.read_csv(os.path.join(basepath, 'static', f.filename), header=None)
            y = data.iloc[:, 0].values.astype(np.float32)  # 将列表转为数组，数据类型为浮点数

            df = pd.DataFrame({"col": y[:260]})
            df.to_excel(basepath + '/static/image_2.xlsx', index=False)

            # print(data)
            xdata = list(range(len(y)))
            plt.plot(xdata, y, 'bo-', label=u'', linewidth=1)
            plt.title("心电数据", size=10)  # 设置表名为“表名”
            # plt.legend()
            plt.xlabel('x', size=10)  # 设置x轴名为“x轴名”
            plt.ylabel('y', size=10)  # 设置y轴名为“y轴名”
            # filename0=f.filename
            # if os.path.exists(os.path.join(basepath, 'static', 'heart.jpg')):
            #     os.remove(os.path.join(basepath, 'static', 'heart.jpg'))
            plt.savefig(os.path.join(basepath, 'static', 'image_2.jpg'))
            plt.close()

            heart_2 = 'Y'
            return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)
        elif f.filename.endswith('.xlsx'):
            data = pd.read_excel(os.path.join(basepath, 'static', f.filename), header=None)
            # print(data)
            y = data.iloc[0, :].values.astype(np.float32)
            df = pd.DataFrame({"col": y[:260]})
            df.to_excel(basepath + '/static/image_2.xlsx', index=False)

            # print(y)

            # print(data)
            xdata = list(range(len(y)))
            plt.plot(xdata, y, 'bo-', label=u'', linewidth=1)
            plt.title("心电数据", size=10)  # 设置表名为“表名”
            # plt.legend()
            plt.xlabel('x', size=10)  # 设置x轴名为“x轴名”
            plt.ylabel('y', size=10)  # 设置y轴名为“y轴名”
            # filename0=f.filename
            plt.savefig(os.path.join(basepath, 'static', 'image_2.jpg'))
            plt.close()

            # return render_template('predict.html', heart=heart, skin=skin, filepath2=filepath)

            heart_2 = 'Y'
            return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)
        else:
            heart_2 = 'Y'
            return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)

        # filepath=upload_path1
        # print(filepath)
        # timestamp = search_records('entries', max(Query().timestamp))
        # print(len('entries'))
        # # timestamp=rec.timestamp
        # print(timestamp)

        # print('321')
        # img = cv2.imread(upload_path)
        # cv2.imwrite(os.path.join(basepath, 'static', 'test1.jpg'), img)
    # send_file(filepath, mimetype="image/jpeg")

    heart_2 = 'N'
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/pred_1')
def pred_1():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    if heart_1 == 'N':
        return jsonify({"error": 1001, "msg": "请选择数据！"})
    basepath = os.path.dirname(__file__)
    data = pd.read_csv(os.path.join(basepath, 'static/image_1.csv'), header=None)
    pred = h_classify(data)
    heart = pred
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/pred_2')
def pred_2():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    if heart_2 == 'N':
        return jsonify({"error": 1001, "msg": "请选择数据！"})
    basepath = os.path.dirname(__file__)
    data = pd.read_excel(os.path.join(basepath, 'static/image_2.xlsx')).values.astype(np.float32)
    pred = hr_classify(data)
    heart = pred
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/pred_3') #生成图片
def pred_3():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    if skin_1 == 'N':
        return jsonify({"error": 1001, "msg": "请选择数据！"})
    basepath = os.path.dirname(__file__)
    data = os.path.join(basepath, 'static/image_3.jpg')
    #pred = segment(data)
    pred = demo()
    #io.imsave(basepath + '/static/image_4.jpg', pred)
    skin_2 = 'Y'
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


@app.route('/pred_4')
def pred_4():
    global heart_1, heart_2, skin_1, skin_2, heart, skin
    if skin_2 == 'N':
        return jsonify({"error": 1001, "msg": "图像未匹配！"})
    basepath = os.path.dirname(__file__)
    data_1 = os.path.join(basepath, 'static/image_3.jpg')
    data_2 = os.path.join(basepath, 'static/image_4.jpg')
    pred = sd_classify((data_1, data_2))
    skin = pred
    return render_template('predict.html', heart_1=heart_1, heart_2=heart_2, skin_1=skin_1, skin_2=skin_2, heart=heart, skin=skin)


if __name__ == '__main__':
    app.run(debug=True, port=5002)
