import os
import sys
import argparse
import random
import numpy as np
import torch
from experiment.run import multiple_run
from utils.utils import boolean_string
from utils.logging import Logger


def main(args):
    print(args)
    # set up seed
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    args.trick = {'labels_trick': args.labels_trick, 'separated_softmax': args.separated_softmax,
                  'kd_trick': args.kd_trick, 'kd_trick_star': args.kd_trick_star, 'review_trick': args.review_trick,
                  'ncm_trick': args.ncm_trick}

    sys.stdout = Logger(os.path.join(args.logs_dir, args.data, args.log_name + '.txt'))
    multiple_run(args, store=args.store, save_path=args.save_path)


if __name__ == "__main__":
    # Commandline arguments
    parser = argparse.ArgumentParser(description="Online Continual Learning PyTorch")
    ########################General#########################
    parser.add_argument('--num_runs', dest='num_runs', default=1, type=int,
                        help='Number of runs (default: %(default)s)')
    parser.add_argument('--seed', dest='seed', default=0, type=int,
                        help='Random seed')
    parser.add_argument('--tag', default='test', type=str)
    parser.add_argument('--logs_dir', default='./logs', type=str)

    ########################Misc#########################
    parser.add_argument('--val_size', dest='val_size', default=0.1, type=float,
                        help='val_size (default: %(default)s)')
    parser.add_argument('--num_val', dest='num_val', default=3, type=int,
                        help='Number of batches used for validation (default: %(default)s)')
    parser.add_argument('--num_runs_val', dest='num_runs_val', default=3, type=int,
                        help='Number of runs for validation (default: %(default)s)')
    parser.add_argument('--num_classes_per_task', default=10, type=int)
    parser.add_argument('--images_per_class', default=10, type=int)
    parser.add_argument('--error_analysis', dest='error_analysis', default=False, type=boolean_string,
                        help='Perform error analysis (default: %(default)s)')
    parser.add_argument('--verbose', type=boolean_string, default=True,
                        help='print information or not (default: %(default)s)')
    parser.add_argument('--store', type=boolean_string, default=False,
                        help='Store result or not (default: %(default)s)')
    parser.add_argument('--save-path', dest='save_path', default=None)

    ########################Agent#########################
    parser.add_argument('--agent', dest='agent', default='ER',
                        choices=['ER', 'EWC', 'AGEM', 'CNDPM', 'LWF', 'ICARL', 'GDUMB', 'ASER', 'SCR', 'SSCR', 'XAI_Contrastive', 'XAI_MemorySelection'],
                        help='Agent selection  (default: %(default)s)')
    parser.add_argument('--update', dest='update', default='random', choices=['random', 'GSS', 'ASER', 'summarize','IG'],
                        help='Update method  (default: %(default)s)')
    parser.add_argument('--retrieve', dest='retrieve', default='random', choices=['MIR', 'random', 'ASER', 'match', 'mem_match','IG','xai'],
                        help='Retrieve method  (default: %(default)s)')

    ########################Optimizer#########################
    parser.add_argument('--optimizer', dest='optimizer', default='SGD', choices=['SGD', 'Adam'],
                        help='Optimizer (default: %(default)s)')
    parser.add_argument('--learning_rate', dest='learning_rate', default=0.1,
                        type=float,
                        help='Learning_rate (default: %(default)s)')
    parser.add_argument('--epoch', dest='epoch', default=1,
                        type=int,
                        help='The number of epochs used for one task. (default: %(default)s)')
    parser.add_argument('--batch', dest='batch', default=10,
                        type=int,
                        help='Batch size (default: %(default)s)')
    parser.add_argument('--test_batch', dest='test_batch', default=128,
                        type=int,
                        help='Test batch size (default: %(default)s)')
    parser.add_argument('--weight_decay', dest='weight_decay', type=float, default=0,
                        help='weight_decay')

    ########################Data#########################
    parser.add_argument('--num_tasks', dest='num_tasks', default=10,
                        type=int,
                        help='Number of tasks (default: %(default)s), OpenLORIS num_tasks is predefined')
    parser.add_argument('--fix_order', dest='fix_order', default=False,
                        type=boolean_string,
                        help='In NC scenario, should the class order be fixed (default: %(default)s)')
    parser.add_argument('--plot_sample', dest='plot_sample', default=False,
                        type=boolean_string,
                        help='In NI scenario, should sample images be plotted (default: %(default)s)')
    parser.add_argument('--data', dest='data', default="cifar10",
                        help='Path to the dataset. (default: %(default)s)')
    parser.add_argument('--cl_type', dest='cl_type', default="nc", choices=['nc', 'ni'],
                        help='Continual learning type: new class "nc" or new instance "ni". (default: %(default)s)')
    parser.add_argument('--ns_factor', dest='ns_factor', nargs='+',
                        default=(0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6), type=float,
                        help='Change factor for non-stationary data(default: %(default)s)')
    parser.add_argument('--ns_type', dest='ns_type', default='noise', type=str, choices=['noise', 'occlusion', 'blur'],
                        help='Type of non-stationary (default: %(default)s)')
    parser.add_argument('--ns_task', dest='ns_task', nargs='+', default=(1, 1, 2, 2, 2, 2), type=int,
                        help='NI Non Stationary task composition (default: %(default)s)')
    parser.add_argument('--online', dest='online', default=True,
                        type=boolean_string,
                        help='If False, offline training will be performed (default: %(default)s)')

    ########################SSD########################
    parser.add_argument('--queue_size', default=64, type=int,
                        help='Number of images in the queue for information summarizing')
    parser.add_argument('--summarize_interval', default=6, type=int,
                        help='Interval between iterations that summarizing is conducted')
    parser.add_argument('--match', default='grad', type=str, choices=['grad', 'feat', 'grad_feat'],
                        help='The matching target between real and synthesized images')
    parser.add_argument('--metric', default='mse', type=str,
                        help='The distance metric')
    parser.add_argument('--lr_img', default=2e-4, type=float,
                        help='The learning rate for updating images that are being summarized')
    parser.add_argument('--mem_weight', default=1, type=float,
                        help='The weight for relationship matching')
    parser.add_argument('--mem_sim_num', default=10, type=int,
                        help='Number of samples for calculating relationship distance')
    parser.add_argument('--mem_extra', default=1, type=int,
                        help='Whether the final loss is direct sum or weighted sum')

    ########################ER#########################
    parser.add_argument('--mem_size', dest='mem_size', default=10000,
                        type=int,
                        help='Memory buffer size (default: %(default)s)')
    parser.add_argument('--eps_mem_batch', dest='eps_mem_batch', default=10,
                        type=int,
                        help='Episode memory per batch (default: %(default)s)')

    ########################EWC##########################
    parser.add_argument('--lambda', dest='lambda_', default=100, type=float,
                        help='EWC regularization coefficient')
    parser.add_argument('--alpha', dest='alpha', default=0.9, type=float,
                        help='EWC++ exponential moving average decay for Fisher calculation at each step')
    parser.add_argument('--fisher_update_after', dest='fisher_update_after', type=int, default=50,
                        help="Number of training iterations after which the Fisher will be updated.")

    ########################MIR#########################
    parser.add_argument('--subsample', dest='subsample', default=50,
                        type=int,
                        help='Number of subsample to perform MIR(default: %(default)s)')

    ########################GSS#########################
    parser.add_argument('--gss_mem_strength', dest='gss_mem_strength', default=10, type=int,
                        help='Number of batches randomly sampled from memory to estimate score')
    parser.add_argument('--gss_batch_size', dest='gss_batch_size', default=10, type=int,
                        help='Random sampling batch size to estimate score')

    ########################ASER########################
    parser.add_argument('--k', dest='k', default=5,
                        type=int,
                        help='Number of nearest neighbors (K) to perform ASER (default: %(default)s)')

    parser.add_argument('--aser_type', dest='aser_type', default="asvm", type=str, choices=['neg_sv', 'asv', 'asvm'],
                        help='Type of ASER: '
                             '"neg_sv" - Use negative SV only,'
                             ' "asv" - Use extremal values of Adversarial SV and Cooperative SV,'
                             ' "asvm" - Use mean values of Adversarial SV and Cooperative SV')

    parser.add_argument('--n_smp_cls', dest='n_smp_cls', default=2.0,
                        type=float,
                        help='Maximum number of samples per class for random sampling (default: %(default)s)')

    ########################CNDPM#########################
    parser.add_argument('--stm_capacity', dest='stm_capacity', default=1000, type=int, help='Short term memory size')
    parser.add_argument('--classifier_chill', dest='classifier_chill', default=0.01, type=float,
                        help='NDPM classifier_chill')
    parser.add_argument('--log_alpha', dest='log_alpha', default=-300, type=float, help='Prior log alpha')

    ########################GDumb#########################
    parser.add_argument('--minlr', dest='minlr', default=0.0005, type=float, help='Minimal learning rate')
    parser.add_argument('--clip', dest='clip', default=10., type=float,
                        help='value for gradient clipping')
    parser.add_argument('--mem_epoch', dest='mem_epoch', default=70, type=int, help='Epochs to train for memory')

    #######################Tricks#########################
    parser.add_argument('--labels_trick', dest='labels_trick', default=False, type=boolean_string,
                        help='Labels trick')
    parser.add_argument('--separated_softmax', dest='separated_softmax', default=False, type=boolean_string,
                        help='separated softmax')
    parser.add_argument('--kd_trick', dest='kd_trick', default=False, type=boolean_string,
                        help='Knowledge distillation with cross entropy trick')
    parser.add_argument('--kd_trick_star', dest='kd_trick_star', default=False, type=boolean_string,
                        help='Improved knowledge distillation trick')
    parser.add_argument('--review_trick', dest='review_trick', default=False, type=boolean_string,
                        help='Review trick')
    parser.add_argument('--ncm_trick', dest='ncm_trick', default=False, type=boolean_string,
                        help='Use nearest class mean classifier')
    parser.add_argument('--mem_iters', dest='mem_iters', default=1, type=int,
                        help='mem_iters')

    ####################Early Stopping######################
    parser.add_argument('--min_delta', dest='min_delta', default=0., type=float,
                        help='A minimum increase in the score to qualify as an improvement')
    parser.add_argument('--patience', dest='patience', default=0, type=int,
                        help='Number of events to wait if no improvement and then stop the training.')
    parser.add_argument('--cumulative_delta', dest='cumulative_delta', default=False, type=boolean_string,
                        help='If True, `min_delta` defines an increase since the last `patience` reset, '
                             'otherwise, it defines an increase after the last event.')

    ####################SupContrast######################
    parser.add_argument('--temp', type=float, default=0.07,
                        help='temperature for loss function')
    parser.add_argument('--buffer_tracker', type=boolean_string, default=False,
                        help='Keep track of buffer with a dictionary')
    parser.add_argument('--warmup', type=int, default=4,
                        help='warmup of buffer before retrieve')
    parser.add_argument('--head', type=str, default='mlp',
                        help='projection head')
    
    #################### XAI ######################
    parser.add_argument('--integrated_grad', type=boolean_string, default=False,
                        help='use integrated gradient to explain')
    parser.add_argument('--integrated_grad_mem', type=boolean_string, default=False,
                        help='calculate the integrated gradient of mem batch')
    parser.add_argument('--model_name', default='er', type=str, help='The name of strategy')  
    parser.add_argument('--log_name', default='er', type=str, help='The name of log file')
    parser.add_argument('--draw_fig', type=boolean_string, default=False,
                        help='draw the fig of integrated gradient')
    parser.add_argument('--draw_freq', dest='draw_freq', default=100, type=int,
                        help='iter of update frequency to draw ig figure.')
    parser.add_argument('--save_fig', type=boolean_string, default=False,
                        help='save the fig of integrated gradient')
    parser.add_argument('--attribution_norm_list', type=boolean_string, default=False,
                        help='calculate the list of attribution norm for integrated gradient')    
    parser.add_argument('--norm_type', dest='norm_type', default="l1", type=str, choices=['l1', 'inf', 'fro'],
                        help='Type of matrix norm to calculate ig')
    parser.add_argument('--ig_weighting', type=boolean_string, default=False,
                        help='weighting the loss with ig') 
    parser.add_argument('--ig_weighting_mem', type=boolean_string, default=False,
                        help='weighting the mem loss with ig') 
    parser.add_argument('--ig_batches', dest='ig_batches', default=1, type=int,
                        help='Number of batches to calcuate ig.')
    parser.add_argument('--cur_importance', dest='cur_importance', default=0.5, type=float,
                        help='cur importance of ig norm weighting for loss of memory batches.')
    parser.add_argument('--mem_importance', dest='mem_importance', default=0.5, type=float,
                        help='mem importance of ig norm weighting for loss of memory batches.')
    parser.add_argument('--ig_time', type=boolean_string, default=False,
                        help='show the time cost of ig') 
    parser.add_argument('--ig_steps', dest='ig_steps', default=1, type=int,
                        help='Number of steps to calcuate ig.')
    parser.add_argument('--igmem_reg', type=boolean_string, default=False,
                        help='regularization of ig norm on mem batch') 
    parser.add_argument('--igmem_reg_factor', dest='igmem_reg_factor', default=1e-3, type=float,
                        help='regularization factor of ig norm on mem batch')
    parser.add_argument('--deeplift', type=boolean_string, default=False,
                        help='use DeepLIFT rather than IG') 
    parser.add_argument('--entropy', type=boolean_string, default=False,
                        help='use entropy regularization for feature attributions') 
    parser.add_argument('--entropy_factor', dest='entropy_factor', default=1e-2, type=float,
                        help='regularization factor of entropy of feature attribution')
    
    #################### XAI ######################
    parser.add_argument('--attr_data_aug', dest='attr_data_aug', type=boolean_string, default=False,
                        help='use attribution guided data augmentation')      
    parser.add_argument('--data_aug_threshold', dest='data_aug_threshold', default=0.5, type=float,
                        help='data augumatation threshold for attribution mask')                 
    parser.add_argument('--data_aug_weight', dest='data_aug_weight', default=0.5, type=float,
                        help='data augumatation weight lambda for image and attribution-masked image')    
    parser.add_argument('--attr_feature_aug', dest='attr_feature_aug', type=boolean_string, default=False,
                        help='use feature guided feature augmentation')  
    parser.add_argument('--feature_aug_weight', dest='feature_aug_weight', default=0.5, type=float,
                        help='feature augumatation weight lambda for feature and attribution-masked feature')    
    parser.add_argument('--attr_model_align', dest='attr_model_align', type=boolean_string, default=False,
                        help='use mode alignment for attribution')
    parser.add_argument('--align_weight', dest='align_weight', default=0.5, type=float,
                        help='align weight for model alignment')    
    parser.add_argument('--init_update_rate', dest='init_update_rate', default=0.1, type=float,
                        help='ema decay of first task for frozen model update')   
    parser.add_argument('--later_update_rate', dest='later_update_rate', default=1e-3, type=float,
                        help='ema decay of later task for frozen model update')     
    parser.add_argument('--update_freq', dest='update_freq', default=100, type=int,
                        help='batch update frequency for frozen model.')
    parser.add_argument('--attr_type', dest='attr_type', default="deeplift", type=str, choices=['deeplift', 'gradient','integrated'],
                        help='Type to calculate attributions')
    parser.add_argument('--attr_baseline', type=str, default='gray', choices=['black', 'gray', 'blur'],
                        help='Baseline for attribution: black (0), gray (0.5), blur (Gaussian blurred input)')
    parser.add_argument('--unified_augmentation', dest='unified_augmentation', type=boolean_string, default=False,
                        help='Compute attribution on combined batch (current+memory) to avoid gradient conflict')
    parser.add_argument('--aug_memory_only', dest='aug_memory_only', type=boolean_string, default=False,
                        help='Only augment memory samples, not current batch')

    #################### XAI-guided Contrastive ######################
    parser.add_argument('--xai_weight', dest='xai_weight', type=float, default=1.0,
                        help='Weight for XAI-guided feature weighting in contrastive loss')
    parser.add_argument('--enable_loss_weighting', dest='enable_loss_weighting', type=boolean_string, default=False,
                        help='Enable XAI-guided loss weighting (Plan A+B combination)')
    parser.add_argument('--loss_weight_alpha', dest='loss_weight_alpha', type=float, default=1.0,
                        help='Loss weighting strength when enable_loss_weighting is True')    

    #################### Manifold XAI ######################
    parser.add_argument('--proj_type', type=str, default='adaptive_pool',
                        choices=['adaptive_pool', 'learned', 'attention', 'cosine', 'metric'],
                        help='Type of attribution projection: learned (MLP), attention (self-attn), '
                             'cosine (geometry-aware hypersphere), metric (learned Mahalanobis)')
    parser.add_argument('--n_prototypes', type=int, default=16,
                        help='Number of prototypes for cosine projector (default: 16)')
    parser.add_argument('--proj_lr', type=float, default=1e-4,
                        help='Learning rate for attribution projector')
    parser.add_argument('--vis_attr', dest='vis_attr', type=boolean_string, default=False,
                        help='use visualization of attribution')

    parser.add_argument('--use_manifold_retrieve', dest='use_manifold_retrieve', type=boolean_string, default=True,
                        help='Use manifold coverage-based retrieval (geometry-centric approach)')
    parser.add_argument('--k_local', dest='k_local', default=10, type=int,
                        help='Number of nearest neighbors for local centrality computation')
    parser.add_argument('--manifold_alpha', dest='manifold_alpha', default=0.5, type=float,
                        help='Balance weight for manifold coverage components (deprecated, equal weight used)')
    parser.add_argument('--vis_batch_id', dest='vis_batch_id', default=0, type=int,
                        help='batch id for visualization of attribution.')

    parser.add_argument('--use_manifold', dest='use_manifold', type=boolean_string, default=False,
                        help='Use Riemannian manifold (hypersphere) projection')
    parser.add_argument('--use_attention', dest='use_attention', type=boolean_string, default=False,
                        help='Use attention mechanism with XAI')
    parser.add_argument('--attention_type', dest='attention_type', type=str, default='both',
                        choices=['spatial', 'channel', 'both'],
                        help='Type of attention: spatial, channel, or both')
    parser.add_argument('--manifold_xai_weight', dest='manifold_xai_weight', type=float, default=1.0,
                        help='Weight for XAI influence in manifold framework')
    parser.add_argument('--temperature', dest='temperature', type=float, default=1.0,
                        help='Temperature for attribution smoothing')

    ####################ACE######################
    parser.add_argument('--if_ace', dest='if_ace', default=False, type=boolean_string,
                        help='if use ER-ACE')
    parser.add_argument('--num_classes', default=10, type=int, help='total num classes for dataset of ER-ACE')
    parser.add_argument('--task_free', dest='task_free', default=False, type=boolean_string,
                        help='if task free for ER-ACE')
    ####################LAS######################
    parser.add_argument('--if_las', dest='if_las', default=False, type=boolean_string,
                        help='if use ER-LAS')
    parser.add_argument('--window_length', dest='window_length', default=1, type=int,
                        help='window length for ER-LAS')
    parser.add_argument('--tau', dest='tau', default=1.0, type=float,
                        help='tau parameter for ER-LAS')

    args = parser.parse_args()
    args.cuda = torch.cuda.is_available()
    main(args)
