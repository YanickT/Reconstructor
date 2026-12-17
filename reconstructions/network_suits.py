from typing import Union, Iterable, List, Tuple, Optional, Callable
import warnings
import time
import copy
import torch
import torch.nn as nn


class Network:
    """
    Default network-class
    Resembles a classical discriminator network with either softmax or sigmoid output (no multi-label)
    """

    def __init__(self, model: nn.Module, lr: float = 1e-3, f_loss: Optional[Callable] = None,
                 device: torch.device = torch.device("cpu")):
        """
        Initialize the network suit for the given model
        :param model: nn.Module = model to be trained
        :param lr: float = learning rate
        :param f: Callable = loss function
        :param device: torch.device = device to perform calculations on
        """
        self.lr = lr
        self.device = device
        self.model = model.to(self.device)

        self.scaler = torch.amp.GradScaler(self.device.type, enabled=(self.device.type == "cuda"))

        if f_loss is None:
            self.f = nn.functional.cross_entropy
        else:
            self.f = f_loss

    def training(self, train_data: Iterable,
                 test_data: Iterable,
                 its: int,
                 optimizer: torch.optim.Optimizer,
                 steps = None,
                 verbose: bool = False,
                 stop_f: Callable = None,
                 metric_fs: List[Callable] = None) -> Tuple[List[float]]:
        """
        Train network on provided training data. Subsequent testing on test data for each epoch
        :param train_data: Iterable = data to train on
        :param test_data: Iterable = data to test with
        :param its: int = number of epochs to train
        :param optimizer: torch.optim.Optimizer = optimizer to use for training
        :param verbose: bool = print information
        :param stop_f: Callable = function(metric_results) -> bool derives if training should be stopped
                                  f(...) -> True stops training
        :param metric_fs: List[Callable] = List of metrics to be calculated on the test data
                                           f(prediction, target) -> metric
        :return: Tuple[List[float]] = loss(epoch), metrics(epoch)
        """
        metrics = []
        t1 = time.time()
        counter = 0
        for i in range(its):
            self.model.train()
            for index, (inp, out) in enumerate(train_data):
                print(f"\r{index} / {len(train_data)}", end="")

                if not (steps is None) and steps >= counter:
                    break
                counter += 1

                o = out.to(self.device, non_blocking=True)
                inp_ = inp.to(self.device, non_blocking=True)  # .to(memory_format=torch.channels_last)

                with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=(self.device.type == "cuda")
                ):
                    x = self.model(inp_)
                    loss = self.f(x, o)

                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # evaluate on test data
            stats = self.eval(test_data, metric_fs)
            metrics.append(stats)
            if stop_f is not None and stop_f(metrics):
                break

            if verbose:
                print(f"\rTraining {(i + 1)} / {its}: {time.time() - t1} with")
                print(f"\tMetrics: {[round(stat, 4) for stat in stats]}")

        if verbose:
            print(f"\nTraining done in {time.time() - t1}s")
        return tuple(zip(*metrics))

    def eval(self, test_data: Iterable, metric_fs: List[Callable] = None) -> List[float]:
        """
        Test network on provided test data
        :param metric_fs: List[Callable] = List of metrics to be calculated on the test data
                                           f(prediction, target) -> metric
        :param test_data: Iterable = data to test with
        :return: List[float] = loss, metrics
        """
        self.model.eval()

        if metric_fs is None:
            metric_fs = []
        metrics = []

        with torch.no_grad():
            for inp, out in test_data:

                o = out.to(self.device, non_blocking=True)  # out.to(self.device)
                inp_ = inp.to(self.device, non_blocking=True)  # .to(memory_format=torch.channels_last)
                with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=(self.device.type == "cuda")
                ):
                    x = self.model(inp_)
                    loss = self.f(x, o)

                metric_temp = [loss.cpu().item()]
                for f in metric_fs:
                    metric_temp.append(f(x, o))
                metrics.append(metric_temp)

        return [sum(metric) / len(metric) for metric in zip(*metrics)]


class ContraNetwork:
    """
    Networks for reconstruction
    This class is not a cascade but holds all reconstruction networks and combines them to the different cascades when
    necessary
    """

    def __init__(self, net: nn.Sequential, conet: nn.Sequential, device: torch.device = torch.device("cpu")):
        """
        Initalize the network based on the information given at net.
        :param net: Sequential = network to create reconstrution networks for
        :param device: torch.device = device to perform calculations on
        """
        self.net = net.to(device)

        self.length = len(conet)
        self.device = device

        self.conet = conet.to(device)
        self.optimiers = [torch.optim.Adam(layer.parameters()) if list(layer.parameters()) else None for
                          layer in conet]

        self.scaler = torch.amp.GradScaler(self.device.type, enabled=(self.device.type == "cuda"))

        # for later reset
        self.initial_conet_state = [
            copy.deepcopy(layer.state_dict())
            for layer in self.conet
        ]

        self.initial_optimizer_state = [
            None if opt is None else copy.deepcopy(opt.state_dict())
            for opt in self.optimiers
        ]

        self.initial_scaler_state = copy.deepcopy(
            self.scaler.state_dict()
        )

    def __len__(self) -> int:
        """
        Get length of network == number of reconstruction networks
        :return: int = number of reconstruction networks
        """
        return self.length

    def reset(self):
        """
        Reset all reconstruction networks and their optimizers
        exactly to their state directly after initialization.
        """

        # reset reconstruction-network weights
        for layer, state in zip(
                self.conet,
                self.initial_conet_state
        ):
            layer.load_state_dict(
                copy.deepcopy(state)
            )

        # reset optimizer states
        for opt, state in zip(
                self.optimiers,
                self.initial_optimizer_state
        ):
            if opt is None:
                continue

            opt.load_state_dict(
                copy.deepcopy(state)
            )

        # reset AMP scaler
        self.scaler.load_state_dict(
            copy.deepcopy(self.initial_scaler_state)
        )

    def set_train_mode(self):
        """
        Set all reconstruction networks into training mode
        :return: void
        """
        for layer in self.conet:
            layer.train()

    def set_eval_mode(self):
        """
        Set all reconstruction networks into eval mode
        :return: void
        """
        for layer in self.conet:
            layer.eval()

    def save(self, path: str):
        """
        Save reconstruction networks at given location
        :param path: str = path + name for file to store data in
        :return: void
        """
        model_dicts = [layer.state_dict() for layer in self.conet]
        optimizer_dicts = [None if opt is None else opt.state_dict() for opt in self.optimiers]
        torch.save({
            "model_state_dict": model_dicts,
            "optimizer_state_dict": optimizer_dicts}, path)

    def load(self, path: str):
        """
        Load reconstruction networks from file at given path
        :param path: str = path to file to load
        :return: void
        """
        data = torch.load(path)
        model_dicts = data["model_state_dict"]
        optimizer_dicts = data["optimizer_state_dict"]
        for seq, model_dict in zip(self.conet, model_dicts):
            seq.load_state_dict(model_dict)

        for opt, opt_dict in zip(self.optimiers, optimizer_dicts):
            if opt is None:
                continue
            opt.load_state_dict(opt_dict)

    def invert_lvl(self, lvl: int, y: torch.tensor) -> torch.tensor:
        """
        Invert the activation of the single layer at depth lvl
        :param lvl: int = level to invert activation
        :param y: torch.tensor = activation of that layer
        :return: torch.tensor = estimation for the activation before that layer
        """
        self.conet[lvl].eval()
        with torch.no_grad():
            res = self.conet[lvl](y)
        return res

    def train(self, train_data: Iterable, its: int = 1, verbose: bool = True, steps=None):
        """
        Train all reconstruction networks
        :param train_data: Iterable = Training data
        :param its: int = number of epochs to train
        :return: void
        """
        t1 = time.time()

        self.set_train_mode()
        indices_flag = False
        c_steps = 0

        for i in range(its):
            if verbose:
                print(f"\nEpoch: {i} / {its}")
            for counter, (inp, _) in enumerate(train_data):
                x = inp.to(self.device)
                with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=(self.device.type == "cuda")
                ):
                    for f, c, opt in zip(self.net, self.conet, self.optimiers):
                        
                        # forward pass
                        with torch.no_grad():
                            x_ = f(x)

                        # filter for max pooling layers with 'return_indices' being True
                        if isinstance(x_, tuple):
                            x_, indices = x_
                            output_size = x.shape
                            indices_flag = True

                        # detach to prevent any unnecessary gradients
                        x_ = x_.detach()
                        if indices_flag:
                            # if this is true, c is an UnPoolConvTrans which requires the indices when called
                            loss = torch.nn.functional.mse_loss(c((x_, indices, output_size)), x)
                            indices_flag = False
                        else:
                            # every other case
                            loss = torch.nn.functional.mse_loss(c(x_), x)

                        if not (opt is None):
                            self.scaler.scale(loss).backward()
                            self.scaler.step(opt)
                            self.scaler.update()
                            opt.zero_grad(set_to_none=True)

                        # override old x
                        x = x_

                if steps is not None:
                    c_steps += 1
                    if c_steps > steps:
                        print(f"\nTraining done in {time.time() - t1}s")
                        return

        if verbose:
            print(f"\nTraining done in {time.time() - t1}s")

    def cascade(self, inp: torch.tensor) -> List[torch.tensor]:
        """
        Calculate the reconstructions for each layer of network for the provided inp data. This is done by
        combining the reconstruction networks into cascades for each depth in the forward network
        :param inp: torch.tensor = input to propagate through net and determine the reconstructions for
        :return: List[torch.tensor] = reconstructions for every layer
        """
        t1 = time.time()

        self.set_eval_mode()

        x_forward = inp.to(self.device)
        images = [x_forward.detach().cpu()]
        with torch.no_grad():
            indices = {}
            output_sizes = {}
            for i, f in enumerate(self.net):
                if i >= len(self.conet):
                    break

                # forward pass through the network
                shape = x_forward.shape
                x_forward = f(x_forward)
                if isinstance(x_forward, tuple):
                    indices[i] = x_forward[1]
                    output_sizes[i] = shape
                    x_forward = x_forward[0]

                # reconstruction
                x_back = x_forward  # .detach()
                for j in range(i, -1, -1):

                    if j in indices:
                        x_back = self.conet[j]((x_back, indices[j], output_sizes[j]))
                    else:
                        x_back = self.conet[j](x_back)

                images.append(x_back.detach().cpu())

        print(f"Cascade done in {time.time() - t1}s")
        return images

    def forward_activations(self, inp: torch.tensor) -> List[torch.tensor]:
        """
        Calculate the reconstructions for each layer of network for the provided inp data. This is done by
        combining the reconstruction networks into cascades for each depth in the forward network
        :param inp: torch.tensor = input to propagate through net and determine the reconstructions for
        :return: List[torch.tensor] = reconstructions for every layer
        """
        t1 = time.time()

        self.set_eval_mode()

        x_forward = inp.to(self.device)
        images = [x_forward.detach().cpu()]
        with torch.no_grad():
            indices = {}
            output_sizes = {}
            for i, f in enumerate(self.net):
                if i >= len(self.conet):
                    break

                # forward pass through the network
                shape = x_forward.shape
                x_forward = f(x_forward)
                if isinstance(x_forward, tuple):
                    indices[i] = x_forward[1]
                    output_sizes[i] = shape
                    x_forward = x_forward[0]

                images.append(x_forward.detach().cpu())

        # print(f"Forward done in {time.time() - t1}s")
        return images
