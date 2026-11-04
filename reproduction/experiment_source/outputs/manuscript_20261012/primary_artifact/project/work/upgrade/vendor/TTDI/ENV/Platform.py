import numpy as np
import sys
import random
sys.path.append('/home/fuxiangwan/Transformer_based_SMCS/compared_experiment/alg')  
import torch
from scipy.stats import truncnorm

#####################

#####################
import pandas as pd 


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class Platform:
    def __init__ (self,parameters):
        self.parameters = parameters
        self.data_file = parameters.data_file
        self.station_num = parameters.station_num
        self.missing_ratio = parameters.missing_ratio
        self.known_slot_length = parameters.known_slot_length


   

    def get_ground_truth_dataset(self):

        data_file = self.data_file
        station_num = self.station_num

        #读取数据文件
        f = open(r"{}".format(data_file))
        string = f.read()
        data_str_list = string.split()
        col_num = int(len(data_str_list)/station_num)
        original_matrix = np.zeros((station_num,col_num))#提前知道数据矩阵的维度，进行整理
        f.close()
        f = open(r"{}".format(data_file))
        line = f.readline()

        i = 0
        while line:
            num = np.array([float(x) for x in line.split()])#默认空格分割
            original_matrix[i, :] = num
            line = f.readline()
            i = i + 1
        f.close()

        return original_matrix




    def introduce_missing_values(self,data):

        missing_ratio = self.missing_ratio
        known_slot_length = self.known_slot_length

        data_with_missing = data.copy()

        rows, cols = data_with_missing.shape
        
        for col in range(known_slot_length,cols):
            num_missing = int(missing_ratio * rows)
        
            missing_indices = np.random.choice(rows, num_missing, replace=False)
            
            data_with_missing[missing_indices, col] = 0

        return data_with_missing


    def get_trust_matrix_and_noise_based_sparse_matrix(self,sparse_matrix,parameters):
        '''
        '''
        if parameters.mode == 'uniform':
            trust_matrix = np.random.rand(sparse_matrix.shape[0],sparse_matrix.shape[1])
        elif parameters.mode == 'normal':
            
            mean = parameters.mean 
            std_dev = parameters.std_dev 

            a, b = (0 - mean) / std_dev, (1 - mean) / std_dev

            trust_matrix = truncnorm.rvs(a, b, loc=mean, scale=std_dev, size=(sparse_matrix.shape[0],sparse_matrix.shape[1]))

        random_matrix = np.random.rand(*trust_matrix.shape)
        noise_based_sparse_matrix = np.where(
            random_matrix > trust_matrix,
            sparse_matrix +  sparse_matrix * np.random.choice([-1, 1], size=(trust_matrix.shape[0], trust_matrix.shape[1]))* np.random.uniform(0.1, 0.5, trust_matrix.shape),
            sparse_matrix
        )

        np.set_printoptions(precision=2)

        return trust_matrix, noise_based_sparse_matrix 


    def worker_options_generate(self):
        worker_num = self.parameters.worker_num 
        option_num = self.parameters.option_num
        option_contain_task_num = self.parameters.option_contain_task_num

        # grid_num = int(region_size[0] *  region_size[1]) 
        grid_num = self.parameters.station_num


        worker_option_matrix = []
        for i in range(worker_num):
            worker_option_list = []
            for j in range(option_num):

                used_tasks = set().union(*worker_option_list)

                available_tasks = list(set(range(grid_num)) - used_tasks)

                option_list = random.sample(available_tasks, option_contain_task_num
                                        )
                worker_option_list.append(option_list)
            worker_option_matrix.append(worker_option_list)
        return worker_option_matrix


    def worker_label_vector (self):
        worker_num = self.parameters.worker_num 
        trust_worker_rate = self.parameters.trust_worker_rate
        known_trust_worker_num = self.parameters.known_trust_worker_num
        p_range_for_ordinary_worker = self.parameters.p_range_for_ordinary_worker

        worker_list = [i for i in range(worker_num)]

        known_trust_worker_list = [i for i in range(known_trust_worker_num)]

        remain_trust_worker_list = random.sample(list(set(worker_list) - set(known_trust_worker_list)), int(trust_worker_rate*worker_num)-known_trust_worker_num)

        trust_worker_list = remain_trust_worker_list + known_trust_worker_list

 
        worker_upload_truth_p = [0] * worker_num

        for trust_id in trust_worker_list:
            worker_upload_truth_p[trust_id] = 1

        import numpy as np
        from scipy.stats import truncnorm

        total_n = self.parameters.worker_num
        remaining_n = total_n - len(trust_worker_list)

        mu = self.parameters.p_mean_for_ordinary_worker #0.5
        sigma = self.parameters.p_sigma_for_ordinary_worker#0.2
        lower, upper = self.parameters.p_range_for_ordinary_worker[0],self.parameters.p_range_for_ordinary_worker[1]

        a, b = (lower - mu) / sigma, (upper - mu) / sigma
        truncated_normal_samples = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=remaining_n)

        np.random.shuffle(truncated_normal_samples)

        all_values_rounded = np.round(truncated_normal_samples, 2)

        n = 0 
        for index , p in enumerate(worker_upload_truth_p):
            if p == 1 :
                continue
            else:

                worker_upload_truth_p[index] = all_values_rounded[n]
            
            n += 1 
        
        return known_trust_worker_list,worker_upload_truth_p


    def generate_option_sensing_data_matrix(self,origin_data_matrix,worker_option_matrix,worker_upload_truth_p):
        worker_num = self.parameters.worker_num
        option_num = self.parameters.option_num


        option_sensing_data_matrix = []
        for worker_index in range(worker_num):
            worker_sensing_data_list = []
            for option_index in range(option_num):
                option_sensing_data_list = []
                for task_index in worker_option_matrix[worker_index][option_index]:


                    origin_data = origin_data_matrix[task_index]

                    worker_p = worker_upload_truth_p[worker_index]
                    if worker_p == 1:
                        sensing_data = origin_data
                        option_sensing_data_list.append(sensing_data)
                    else:

                        random_value = round(random.random(),2)
                        noise_value = np.random.choice([-1, 1]) * np.random.uniform(0.1, 0.5) * origin_data 

                        if random_value > worker_p :
                            sensing_data = np.round(origin_data + noise_value,2)
                        else:
                            sensing_data = origin_data
                        option_sensing_data_list.append(sensing_data)
                worker_sensing_data_list.append(option_sensing_data_list)
            option_sensing_data_matrix.append(worker_sensing_data_list)
        return option_sensing_data_matrix

    def recruit_trust_worker(self,worker_option_matrix,known_trust_worker_list):

        sensing_data_num = int(self.station_num * (1 - self.missing_ratio))


        selected_trust_task_set = set()
        selected_trust_worker_option_list = []

        for trust_worker_id in known_trust_worker_list:

            candidate_option_list = worker_option_matrix[trust_worker_id]
            
            utility_option_list = [len(set(option)-selected_trust_task_set) for option in candidate_option_list]
            #
            selected_option_index = utility_option_list.index(max(utility_option_list))
            if utility_option_list[selected_option_index] == 0:
                break

            #
            selected_trust_worker_option_list.append([trust_worker_id,selected_option_index])
            #
            selected_trust_task_set = selected_trust_task_set | set(candidate_option_list[selected_option_index])
            #
            if len(selected_trust_task_set) >= sensing_data_num:
                break
        return selected_trust_task_set,selected_trust_worker_option_list
        #


    def recruit_unknown_worker_and_undate_trust_degree (self,selected_trust_task_set,worker_option_matrix,worker_true_times_list,worker_false_times_list,con_worker_list,known_trust_worker_list,origin_data_matrix,option_sensing_data_matrix):
        #
        sensing_data_num = int(self.station_num * (1 - self.missing_ratio))
        option_contain_task_num = self.parameters.option_contain_task_num

        verify_ratio = self.parameters.verify_ratio

        #
        verify_task_num = 0


        selected_task_set = selected_trust_task_set
        selected_unknown_worker_option_list = []

        while True:
            if len(selected_task_set) >= sensing_data_num:
                break
            utility_unknown_worker_option_matrix = []
            utility_con_worker_option_matrix = []
            
            for worker_id, worker_option_list in enumerate(worker_option_matrix):
                if len(selected_unknown_worker_option_list) >= 1:
                    if worker_id in np.array(selected_unknown_worker_option_list).T[0]:
                        utility_unknown_worker_option_list = [-1] * len(worker_option_list)
                        utility_con_worker_option_list = [-1] * len(worker_option_list)

                    elif worker_id in known_trust_worker_list:
                        utility_unknown_worker_option_list = [-1] * len(worker_option_list)
                        utility_con_worker_option_list = [-1] * len(worker_option_list)

                    elif worker_id in con_worker_list :
                        utility_unknown_worker_option_list = [-1] * len(worker_option_list)
                        #
                        worker_trust = worker_true_times_list[worker_id] /(worker_true_times_list[worker_id] + worker_false_times_list[worker_id])
                        utility_con_worker_option_list = [worker_trust * (option_contain_task_num-len(selected_task_set & set(option)))  for option in worker_option_list ]

                    else:
                        utility_con_worker_option_list = [-1] * len(worker_option_list)
                        #
                        worker_trust = worker_true_times_list[worker_id] /(worker_true_times_list[worker_id] + worker_false_times_list[worker_id])
                        #
                        if verify_task_num > int(sensing_data_num * verify_ratio):
                            utility_unknown_worker_option_list = [worker_trust * (option_contain_task_num-len(selected_task_set & set(option)))  for option in worker_option_list ]
                        else:
                            utility_unknown_worker_option_list = [worker_trust * (option_contain_task_num-len(selected_task_set & set(option))) + len(selected_trust_task_set & set(option))  for option in worker_option_list ]
                
                else:
                    if worker_id in known_trust_worker_list:
                        utility_unknown_worker_option_list = [-1] * len(worker_option_list)
                        utility_con_worker_option_list = [-1] * len(worker_option_list)

                    elif worker_id in con_worker_list :
                        utility_unknown_worker_option_list = [-1] * len(worker_option_list)
                        #
                        worker_trust = worker_true_times_list[worker_id] /(worker_true_times_list[worker_id] + worker_false_times_list[worker_id])
                        utility_con_worker_option_list = [worker_trust * (option_contain_task_num-len(selected_task_set & set(option)))  for option in worker_option_list ]

                    else:
                        utility_con_worker_option_list = [-1] * len(worker_option_list)
                        #
                        worker_trust = worker_true_times_list[worker_id] /(worker_true_times_list[worker_id] + worker_false_times_list[worker_id])

                        if verify_task_num > int(sensing_data_num * verify_ratio):
                            utility_unknown_worker_option_list = [worker_trust * (option_contain_task_num-len(selected_task_set & set(option)))  for option in worker_option_list ]
                        else:
                            utility_unknown_worker_option_list = [worker_trust * (option_contain_task_num-len(selected_task_set & set(option))) + len(selected_trust_task_set & set(option))  for option in worker_option_list ]

                utility_unknown_worker_option_matrix.append(utility_unknown_worker_option_list)
                utility_con_worker_option_matrix.append(utility_con_worker_option_list)

            #
            unknown_arr = np.array(utility_unknown_worker_option_matrix)
            unknown_max_idx = np.unravel_index(np.argmax(unknown_arr), unknown_arr.shape)
            
            con_arr = np.array(utility_con_worker_option_matrix)
            con_max_idx = np.unravel_index(np.argmax(con_arr), con_arr.shape)

            if unknown_arr[unknown_max_idx] != -1  and  con_arr[con_max_idx] != -1:

                #
                con_worker_trust = worker_true_times_list[con_max_idx[0]] /(worker_true_times_list[con_max_idx[0]] + worker_false_times_list[con_max_idx[0]])

                unknown_worker_trust = worker_true_times_list[unknown_max_idx[0]] /(worker_true_times_list[unknown_max_idx[0]] + worker_false_times_list[unknown_max_idx[0]])

                #
                if con_worker_trust > unknown_worker_trust:
                    selected_unknown_worker_option_list.append(list(con_max_idx))
                    max_idx = con_max_idx
                else:
                    selected_unknown_worker_option_list.append(list(unknown_max_idx))       
                    max_idx = unknown_max_idx
                

                    for index, task in enumerate(worker_option_matrix[max_idx[0]][max_idx[1]]):
                        if task in selected_trust_task_set:
                            #
                            verify_task_num += 1

                            origin_data = origin_data_matrix[task]

                            #
                            sensing_data = option_sensing_data_matrix[max_idx[0]][max_idx[1]][index]
                            #
                            if sensing_data == origin_data:
                                worker_true_times_list[max_idx[0]] += 1
                                # #
                                # worker_trust_list[max_idx[0]] = worker_trust_list[max_idx[0]]
                            else:
                                #
                                worker_false_times_list[max_idx[0]] += 1
            elif unknown_arr[unknown_max_idx] != -1  and  con_arr[con_max_idx] == -1:
                selected_unknown_worker_option_list.append(list(unknown_max_idx))       
                max_idx = unknown_max_idx
            

                for index, task in enumerate(worker_option_matrix[max_idx[0]][max_idx[1]]):
                    if task in selected_trust_task_set:
                        #
                        verify_task_num += 1

                        origin_data = origin_data_matrix[task]

                        #
                        sensing_data = option_sensing_data_matrix[max_idx[0]][max_idx[1]][index]
                        #
                        if sensing_data == origin_data:
                            worker_true_times_list[max_idx[0]] += 1
                            # #
                            # worker_trust_list[max_idx[0]] = worker_trust_list[max_idx[0]]
                        else:
                            #
                            worker_false_times_list[max_idx[0]] += 1
            elif unknown_arr[unknown_max_idx] == -1  and  con_arr[con_max_idx] != -1:
                selected_unknown_worker_option_list.apppend(list(con_max_idx))
                max_idx = con_max_idx
            else:
                print('the task is not enough！！！！！')

            #
            selected_task_set = selected_task_set | set(worker_option_matrix[max_idx[0]][max_idx[1]])



        return selected_unknown_worker_option_list, worker_true_times_list, worker_false_times_list,verify_task_num

    def obtain_trust_label_matrix_and_sensing_data_matrix_for_ST (self,selected_trust_worker_option_list,selected_unknown_worker_option_list,option_sensing_data_matrix,ST_worker_sensing_index_matrix,ST_sparse_sensing_data_matrix,worker_option_matrix,worker_trust_list):

        worker_sensing_index_vector = np.ones((self.parameters.station_num,)).astype(int) * (-1)
        sparse_sensing_data_vector = np.zeros((self.parameters.station_num,)).astype(float)


            #
        for selected_trust_worker_option in selected_trust_worker_option_list:
                #
            task_list = worker_option_matrix[selected_trust_worker_option[0]][selected_trust_worker_option[1]]
            for index,task in enumerate(task_list):


                worker_sensing_index_vector[task] = selected_trust_worker_option[0] 

                    #
                sensing_data = option_sensing_data_matrix[selected_trust_worker_option[0]][selected_trust_worker_option[1]][index]
                # 
                sparse_sensing_data_vector[task] = sensing_data
                
                    
        for selected_unknown_worker_option in selected_unknown_worker_option_list:
                #
            task_list = worker_option_matrix[selected_unknown_worker_option[0]][selected_unknown_worker_option[1]]
            for index,task in enumerate(task_list):
                # row = task // origin_data_matrix.shape[1]
                # col = task % origin_data_matrix.shape[1]
                # if worker_sensing_index_matrix[row,col] != -1:

                if worker_sensing_index_vector[task] != -1:

                    #
                    pre_worker_trust = worker_trust_list[worker_sensing_index_vector[task]]  
                    now_worker_trust = worker_trust_list[selected_unknown_worker_option[0]]
                    if pre_worker_trust > now_worker_trust:
                        continue
                    else:
                        worker_sensing_index_vector[task] = selected_unknown_worker_option[0] 
                            #
                        sensing_data = option_sensing_data_matrix[selected_unknown_worker_option[0]][selected_unknown_worker_option[1]][index]
                        sparse_sensing_data_vector[task] = sensing_data 
                else:
                    worker_sensing_index_vector[task] = selected_unknown_worker_option[0] 
                        #
                    sensing_data = option_sensing_data_matrix[selected_unknown_worker_option[0]][selected_unknown_worker_option[1]][index]
                    sparse_sensing_data_vector[task] = sensing_data 



        if len(ST_worker_sensing_index_matrix) == 0:
            ST_worker_sensing_index_matrix = worker_sensing_index_vector.reshape(-1, 1).copy()
        else:
            ST_worker_sensing_index_matrix = np.hstack((ST_worker_sensing_index_matrix,worker_sensing_index_vector.reshape(-1, 1))) 

        #
        if len(ST_sparse_sensing_data_matrix) == 0:
            ST_sparse_sensing_data_matrix = sparse_sensing_data_vector.reshape(-1, 1).copy()
        else:
            ST_sparse_sensing_data_matrix = np.hstack((ST_sparse_sensing_data_matrix,sparse_sensing_data_vector.reshape(-1, 1))) 

        return ST_worker_sensing_index_matrix,ST_sparse_sensing_data_matrix


    def obtain_sparse_matrix_and_trust_matrix(self,ST_origin_data_matrix):
        #
        worker_num = self.parameters.worker_num
        known_slot_length = self.parameters.known_slot_length
        max_slot = self.parameters.sparse_matrix_length
        sensing_data_num = int(self.station_num * (1 - self.missing_ratio))

        #
        worker_true_times_list = [1] * worker_num
        worker_false_times_list = [1] * worker_num
        con_worker_list = []

        trust_threshold = self.parameters.trust_threshold

            #
        con_thre = self.parameters.con_thre

            #
        worker_trust_matrix = []


            #
        ST_worker_sensing_index_matrix = []
        ST_sparse_sensing_data_matrix = []


        known_trust_worker_list,worker_upload_truth_p = self.worker_label_vector ()


        #
        verify_task_num_matrix = []

        #
        verify_task_num = 0

 

        for slot in range(known_slot_length,max_slot):
            #
            worker_option_matrix = self.worker_options_generate()


            ######################################
 
            origin_data_matrix = ST_origin_data_matrix[:,slot]

            option_sensing_data_matrix = self.generate_option_sensing_data_matrix(origin_data_matrix,worker_option_matrix,worker_upload_truth_p)

            #####################################
            #
            selected_trust_task_set,selected_trust_worker_option_list=self.recruit_trust_worker(worker_option_matrix,known_trust_worker_list)


            #######################################
            selected_unknown_worker_option_list, worker_true_times_list, worker_false_times_list,verify_task_num = self.recruit_unknown_worker_and_undate_trust_degree (selected_trust_task_set,worker_option_matrix,worker_true_times_list,worker_false_times_list,con_worker_list,known_trust_worker_list,origin_data_matrix,option_sensing_data_matrix)


            verify_task_num_matrix.append(verify_task_num)


            worker_trust_list = []
            for worker_id in range(worker_num):
                if worker_id in known_trust_worker_list:
                    worker_trust_list.append(1)
                    continue
                worker_trust = worker_true_times_list[worker_id]/(worker_true_times_list[worker_id]+worker_false_times_list[worker_id])
                if worker_trust >= trust_threshold:
                    known_trust_worker_list.append(worker_id)
                worker_trust_list.append(worker_trust)

            #

            worker_trust_matrix.append(worker_trust_list)

                #
            if len(worker_trust_matrix) == 1:
                worker_deta_trust_list = worker_trust_matrix[0]
            else:
                worker_deta_trust_list = [np.abs(x - y) for x, y in zip(worker_trust_matrix[-1], worker_trust_matrix[-2])]

                #
            con_worker_lable_list = [ 1 if 0 < deta_trust <= con_thre else 0 for deta_trust in worker_deta_trust_list]
            con_worker_list.extend([i for i, val in enumerate(con_worker_lable_list) if val == 1]) 

            ST_worker_sensing_index_matrix,ST_sparse_sensing_data_matrix = self.obtain_trust_label_matrix_and_sensing_data_matrix_for_ST (selected_trust_worker_option_list,selected_unknown_worker_option_list,option_sensing_data_matrix,ST_worker_sensing_index_matrix,ST_sparse_sensing_data_matrix,worker_option_matrix,worker_trust_list)

            #
            last_worker_trust_list = worker_trust_matrix[-1]
            ST_sensing_trust_matrix = ST_worker_sensing_index_matrix.copy().astype(float)
            #
            for worker_index in range(worker_num):
                worker_trust = np.round(last_worker_trust_list[worker_index],2)
                ST_sensing_trust_matrix[ST_sensing_trust_matrix == worker_index] = worker_trust
                ST_sensing_trust_matrix[ST_sensing_trust_matrix == -1] = 0


        return ST_sparse_sensing_data_matrix,ST_sensing_trust_matrix,con_worker_list,worker_trust_matrix,verify_task_num_matrix,ST_worker_sensing_index_matrix,worker_upload_truth_p














