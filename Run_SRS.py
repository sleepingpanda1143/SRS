import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = "3"
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"   
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import json
import STL


import numpy as np
import tensorflow as tf
np.random.seed(0)
tf.random.set_seed(0)

# GPU优化配置
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # 启用内存增长，避免一次性分配所有GPU内存
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU配置完成: {len(gpus)} 个GPU可用")
    except RuntimeError as e:
        print(f"GPU配置失败: {e}")
else:
    print("未检测到GPU，将使用CPU")
import pickle as pkl
import TSDTransform as tsd
import OOD_Auroc_utils as au

from CVAE_Keras import CVAE_model
from utils_ import adjust_seg_size, adjust_labels
from absl import app, flags
FLAGS = flags.FLAGS
from sklearn.metrics import roc_auc_score

path_dict = {
'cvae_align': "SeasonalRatio/CVAE_Align/",
'rescvae_align': "SeasonalRatio/ResCVAE_Align/",
'stl': "SeasonalRatio/STL/",
'stl_align': "SeasonalRatio/STL_Align/",
'rstl_align': "SeasonalRatio/RSTL_Align/",
'results_align': "SeasonalRatio/Results_Align/"
}

for path in path_dict.values():
    try:
        os.makedirs(path)
    except FileExistsError:
        continue
    
def align_set(X_train, y_train_int, input_stl, CLASS_NB, align_iter=5): 
    X_train_aligned = np.zeros((0,)+X_train.shape[1:])
    y_train_aligned_int = np.zeros((0,))

    for cl in range(CLASS_NB):
        print('Aligning', cl+1, '/', CLASS_NB, '...')
        index = np.argwhere(y_train_int==cl).flatten()
        X_set = X_train[index]
        X_set_aligned = tsd.optimize_alignment_to_pattern(input_stl.pattern[cl], X_set, iterations=align_iter)
        X_train_aligned = np.concatenate([X_train_aligned, X_set_aligned], axis=0)
        y_train_aligned_int = np.concatenate([y_train_aligned_int, cl*np.ones(len(index), dtype=int)])
    
    y_train_aligned = tf.keras.utils.to_categorical(y_train_aligned_int)
    
    return X_train_aligned, y_train_aligned_int, y_train_aligned


def main(argv):
    ## Load Data
    json_param = "datasets_parameters.json"
    with open(json_param) as jf:
        info = json.load(jf)
        d = info[FLAGS.dataset_name]
        path = d['path']
        SEG_SIZE = d['SEG_SIZE']
        CHANNEL_NB = d['CHANNEL_NB']
        CLASS_NB = d['CLASS_NB']
    print("Dataset: {}".format(FLAGS.dataset_name))
    X_train, y_train_int, X_test, y_test_int = pkl.load(open(path, 'rb'))
    #min_train = np.min(np.min(X_train, axis=2), axis=0).flatten()
    #max_train = np.min(np.min(X_train, axis=2), axis=0).flatten()
    min_train = np.min(X_train)
    max_train = np.max(X_train)
    X_train = X_train.reshape((-1, SEG_SIZE, CHANNEL_NB))
    X_test = X_test.reshape((-1, SEG_SIZE, CHANNEL_NB))
    
    ## STL Data decomp
    if os.path.isfile(path_dict['stl']+FLAGS.dataset_name+"_STL_decomp.pkl"):    
        input_stl = pkl.load(open(path_dict['stl']+FLAGS.dataset_name+"_STL_decomp.pkl", 'rb'))
    else:
        input_stl = STL.STL_decomp(SEG_SIZE, CHANNEL_NB, X_train, y_train_int)
        pkl.dump(input_stl, open(path_dict['stl']+FLAGS.dataset_name+"_STL_decomp.pkl", 'wb'))
                
                
    ## Align X_train
    X_train, y_train_int, y_train = align_set(X_train, y_train_int, input_stl, CLASS_NB, align_iter=FLAGS.align_iter)
    X_train = X_train.astype(np.float32)
    min_train = X_train.min(axis=(0, 1)).astype(np.float32)   # 形状 (CHANNEL_NB,)
    max_train = X_train.max(axis=(0, 1)).astype(np.float32)
    ## Train Data CVAE 
    print("Preparing CVAE models . . .")
    
    # 检查GPU使用情况
    if tf.config.list_physical_devices('GPU'):
        print(f"使用GPU进行训练，批次大小: {FLAGS.batch_size}")
    else:
        print("使用CPU进行训练")
    
    # min_train = np.asarray(min_train, dtype=np.float32)
    # max_train = np.asarray(max_train, dtype=np.float32)
    
    cvae = CVAE_model(FLAGS.latent_size, SEG_SIZE, CHANNEL_NB, CLASS_NB, min_train=min_train, max_train=max_train,
                      arch=FLAGS.arch, show_summary=0)
    # cvae_model_path   = os.path.join(path_dict['cvae_align'],   f"CVAE_{FLAGS.dataset_name}_{FLAGS.arch}.weights.h5")
    # # cvae_model_path = path_dict['cvae_align']+"CVAE_"+FLAGS.dataset_name+"_"+FLAGS.arch+"_weights"
    
    # if os.path.isfile(cvae_model_path+".index") and not FLAGS.train_ml:
    #     cvae.train(X_train, y_train, checkpoint_path=cvae_model_path, 
    #             new_train=False)
    # else:
    #     cvae.train(X_train, y_train, checkpoint_path=cvae_model_path,  
    #                 epochs=FLAGS.epochs, batch_size=FLAGS.batch_size, new_train=True, verbose=0)
    # 训练原模型
    cvae_model_path = os.path.join(path_dict['cvae_align'],
                                f"CVAE_{FLAGS.dataset_name}_{FLAGS.arch}.weights.h5")
    if os.path.isfile(cvae_model_path) and not FLAGS.train_ml:
        cvae.train(X_train, y_train, checkpoint_path=cvae_model_path, new_train=False)
    else:
        cvae.train(X_train, y_train, checkpoint_path=cvae_model_path,
                epochs=FLAGS.epochs, batch_size=FLAGS.batch_size, new_train=True, verbose=0)
                    
    
    ## STL Data decomp
    if os.path.isfile(path_dict['stl_align']+FLAGS.dataset_name+"_STL_decomp.pkl"):    
        input_stl = pkl.load(open(path_dict['stl_align']+FLAGS.dataset_name+"_STL_decomp.pkl", 'rb'))
    else:
        input_stl = STL.STL_decomp(SEG_SIZE, CHANNEL_NB, X_train, y_train_int)
        pkl.dump(input_stl, open(path_dict['stl_align']+FLAGS.dataset_name+"_STL_decomp.pkl", 'wb'))
            
            
    #Residulas on Train data
    residuals_train, res_labels = input_stl.residuals_of(X_train, y_train_int)
    residuals_train = residuals_train.astype(np.float32)
    min_res = residuals_train.min(axis=(0, 1)).astype(np.float32)
    max_res = residuals_train.max(axis=(0, 1)).astype(np.float32)
    res_labels_hot = tf.keras.utils.to_categorical(res_labels)
    
    #Residuals on Test data
    X_test, y_test_int, y_test = align_set(X_test, y_test_int, input_stl, CLASS_NB, align_iter=FLAGS.align_iter)
    residuals_test, res_labels_test = input_stl.residuals_of(X_test, y_test_int)
    res_labels_test_hot = tf.keras.utils.to_categorical(res_labels_test)
    
    ## Train Residuals CVAE 
    # min_train = np.min(np.min(residuals_train, axis=2), axis=0).flatten()
    # max_train = np.max(np.max(residuals_train, axis=2), axis=0).flatten()
    # min_train = np.min(residuals_train)
    # max_train = np.max(residuals_train)
    rescvae = CVAE_model(FLAGS.latent_size, SEG_SIZE, CHANNEL_NB, CLASS_NB, min_train=min_res, max_train=max_res,
                      arch=FLAGS.arch, show_summary=0)
    # 训练残差模型
    rescvae_model_path = os.path.join(path_dict['rescvae_align'],
                                    f"CVAE_{FLAGS.dataset_name}_{FLAGS.arch}.weights.h5")
    if os.path.isfile(rescvae_model_path) and not FLAGS.train_ml:
        rescvae.train(residuals_train, res_labels_hot, checkpoint_path=rescvae_model_path, new_train=False)
    else:
        rescvae.train(residuals_train, res_labels_hot, checkpoint_path=rescvae_model_path,
                    epochs=500, batch_size=32, new_train=True, verbose=0)

    # rescvae_model_path= os.path.join(path_dict['rescvae_align'],f"CVAE_{FLAGS.dataset_name}_{FLAGS.arch}.weights.h5")
    # # rescvae_model_path = path_dict['rescvae_align']+"CVAE_"+FLAGS.dataset_name+"_"+FLAGS.arch+"_weights"
    # if os.path.isfile(rescvae_model_path+".index") and not FLAGS.train_ml:
    #     rescvae.train(residuals_train, res_labels_hot, checkpoint_path=rescvae_model_path, 
    #             new_train=False)
    # else:
    #     rescvae.train(residuals_train, res_labels_hot, checkpoint_path=rescvae_model_path,  
    #                 epochs=500, batch_size=32, new_train=True, verbose=0)
      
    ## SRS on In-Distribution data
    print("-- In-Distribution processing . . .")
    
    ll_x_in = cvae.likelihood(X_train, y_train,  mc_range=50)
    ll_rem_in = rescvae.likelihood(residuals_train, res_labels_hot,  mc_range=50)
    
    ratio1 = ll_x_in/ll_rem_in
    pkl.dump([ratio1, ll_x_in, ll_rem_in], open(path_dict['results_align']+FLAGS.dataset_name+"_res.pkl", 'wb'))
    
    ll_x_in_test = cvae.likelihood(X_test, y_test,  mc_range=50)
    ll_rem_in_test = rescvae.likelihood(residuals_test, res_labels_test_hot,  mc_range=50)
    
    ratio_test = ll_x_in_test/ll_rem_in_test
    pkl.dump([ratio_test, ll_x_in_test, ll_rem_in_test], open(path_dict['results_align']+FLAGS.dataset_name+"_res_onTest.pkl", 'wb'))
  
    ## Define out_data as real world distribution
    print("-- In-domain OOD Data . . .")
    ratio_on_ood = {}
    with open(json_param) as jf:
        info = json.load(jf)
        d = info[FLAGS.dataset_name_ood]
        path = d['path']
    #Data Reading
    ood_X_train, ood_y_train_int, ood_X_test, ood_y_test_int = pkl.load(open(path, 'rb'))
    #adjust OOD data to IN data
    ood_X_train = adjust_seg_size(ood_X_train, (SEG_SIZE, CHANNEL_NB))       
    ood_X_test = adjust_seg_size(ood_X_test, (SEG_SIZE, CHANNEL_NB)) 
    ood_y_train_int = adjust_labels(ood_y_train_int, CLASS_NB)
    ood_y_test_int = adjust_labels(ood_y_test_int, CLASS_NB)
    
    ood_X_train = ood_X_train.reshape((-1, SEG_SIZE, CHANNEL_NB))
    ood_X_test = ood_X_test.reshape((-1, SEG_SIZE, CHANNEL_NB))
    ood_X = np.concatenate([ood_X_train, ood_X_test], axis=0)
    ood_y_train = tf.keras.utils.to_categorical(ood_y_train_int)
    ood_y_test = tf.keras.utils.to_categorical(ood_y_test_int)
    ood_y_int = np.concatenate([ood_y_train_int, ood_y_test_int], axis=0)
    ood_y = np.concatenate([ood_y_train, ood_y_test], axis=0)
    # ood_x, ood_y_int, ood_y = align_set(ood_X, ood_y_int, input_stl, CLASS_NB, align_iter=FLAGS.align_iter) #Align
        
    # residuals_ood, res_ood_labels = input_stl.residuals_of(ood_X, ood_y_int)
    # res_ood_labels_hot = tf.keras.utils.to_categorical(res_ood_labels)
    
    # ll_x_ood = cvae.likelihood(ood_X, ood_y,  mc_range=50)
    # ll_x_ood_rem = rescvae.likelihood(residuals_ood, res_ood_labels_hot,  mc_range=50)
    
    # ratio_ood = ll_x_ood/ll_x_ood_rem
    
    # ratio_on_ood[FLAGS.dataset_name_ood] = [ratio_ood, ll_x_ood, ll_x_ood_rem]
    # pkl.dump([ratio_on_ood], open(path_dict['results_align']+FLAGS.dataset_name+"_OODres.pkl", 'wb'))
    # 对齐
    ood_X_aligned, ood_y_int_aligned, ood_y_aligned = align_set(
        ood_X, ood_y_int, input_stl, CLASS_NB, align_iter=FLAGS.align_iter
    )

    # 残差要用对齐后的数据
    residuals_ood, res_ood_labels = input_stl.residuals_of(ood_X_aligned, ood_y_int_aligned)
    res_ood_labels_hot = tf.keras.utils.to_categorical(res_ood_labels)

    # 似然也要用对齐后的数据 + 同步的一热标签
    ll_x_ood     = cvae.likelihood(ood_X_aligned, ood_y_aligned,  mc_range=50)
    ll_x_ood_rem = rescvae.likelihood(residuals_ood, res_ood_labels_hot,  mc_range=50)

    ratio_ood = ll_x_ood / ll_x_ood_rem
    ratio_on_ood = {FLAGS.dataset_name_ood: [ratio_ood, ll_x_ood, ll_x_ood_rem]}
    pkl.dump([ratio_on_ood], open(path_dict['results_align']+FLAGS.dataset_name+"_OODres.pkl", 'wb'))
    
    # ## Compute AUROC score

    # ratio1, _, _ = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_res.pkl", 'rb'))
    # ratio_test, _, _ = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_res_onTest.pkl", 'rb'))
    # ratio_in = np.concatenate([ratio1, ratio_test])    
    # ratio_on_ood = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_OODres.pkl", 'rb'))[0]
    
    # y = np.concatenate([np.zeros_like(ratio_in), np.ones_like(ratio_on_ood)])  # 0=ID, 1=OOD
    # s = np.concatenate([ratio_in, ratio_on_ood])

    # print("AUC(score):  ", roc_auc_score(y, s))
    # print("AUC(-score): ", roc_auc_score(y, -s))
    # print("means: ID=%.4f  OOD=%.4f" % (np.mean(ratio_in), np.mean(ratio_on_ood)))

    # ratio_ood, ll_x_ood, ll_x_ood_rem = ratio_on_ood[FLAGS.dataset_name_ood]
    # ratio_dict_real = {
    #         'in': ratio_in,
    #         'ood': ratio_ood
    #     }
    # ratio_elements, ratio_labels = au.label_ratio(ratio_dict_real)
    # real_auroc_ratio ="%.2f"%au.auroc(ratio_in, ratio_elements, ratio_labels)
    # print("AUROC score: ", real_auroc_ratio)
    # ---- Compute AUROC score ----
    
    # ratio1, _, _ = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_res.pkl", 'rb'))
    # ratio_test, _, _ = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_res_onTest.pkl", 'rb'))
    # ratio_in = np.concatenate([ratio1, ratio_test])  # 1D array

    # ood_dict = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_OODres.pkl", 'rb'))[0]
    # # 取出真正的 OOD 数组（第 0 个元素是 ratio_ood，其后是两个 ll）
    # ratio_ood = ood_dict[FLAGS.dataset_name_ood][0]  # 也是 1D array

    # # 构造标签与分数
    # y = np.concatenate([
    #     np.zeros(ratio_in.shape[0], dtype=np.int32), 
    #     np.ones(ratio_ood.shape[0], dtype=np.int32)
    # ])
    # s = np.concatenate([ratio_in, ratio_ood])
    ratio1, _, _  = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_res.pkl", 'rb'))
    ratio_test, _, _ = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_res_onTest.pkl", 'rb'))
    ratio_in = np.asarray(np.concatenate([ratio1, ratio_test]), dtype=np.float32)  # (N_in,)

    ood_dict  = pkl.load(open(path_dict['results_align']+FLAGS.dataset_name+"_OODres.pkl", 'rb'))[0]
    ratio_ood = np.asarray(ood_dict[FLAGS.dataset_name_ood][0], dtype=np.float32)  # (N_ood,)

    assert ratio_in.ndim == 1 and ratio_ood.ndim == 1, (ratio_in.shape, ratio_ood.shape)

    y = np.concatenate([
        np.zeros(ratio_in.shape[0], dtype=np.int32),
        np.ones (ratio_ood.shape[0], dtype=np.int32)
    ])
    s = np.concatenate([ratio_in, ratio_ood])

    print("AUC(score):  ", roc_auc_score(y, s))
    print("AUC(-score): ", roc_auc_score(y, -s))
    print("means: ID=%.4f  OOD=%.4f" % (np.mean(ratio_in), np.mean(ratio_ood)))

    # 你原来的自定义评估也可以继续用（不过它要求正确的输入）
    ratio_dict_real = {'in': ratio_in, 'ood': ratio_ood}
    ratio_elements, ratio_labels = au.label_ratio(ratio_dict_real)
    real_auroc_ratio = "%.2f" % au.auroc(ratio_in, ratio_elements, ratio_labels)
    print("AUROC score: ", real_auroc_ratio)

        
if __name__=="__main__":
   flags.DEFINE_string('dataset_name', 'Cricket', 'Dataset name')
   flags.DEFINE_string('dataset_name_ood', 'Epilepsy', 'Dataset name')
   flags.DEFINE_boolean('train_ml', True, 'True: Train models; False: Load models')
   flags.DEFINE_integer('latent_size', 32, 'Dimension of the latent space')
   flags.DEFINE_string('arch', 'CONV', 'Model architecture')
   flags.DEFINE_integer('batch_size', 128, 'Batch size')
   flags.DEFINE_integer('epochs', 500, 'Epochs')
   flags.DEFINE_integer('align_iter', 5, 'Number of iterations for alignment process')
   app.run(main)            
