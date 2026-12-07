# external imports
import time
from itertools import compress
import numpy as np
from tqdm import tqdm

# internal imports
from .proposal import *
from .proposal import _setup_for_chain
from .utils import *
from .exceptions import ModelEvaluationError
from .failures import FailureTracker, create_initial_links
from .rng import init_with_chain_rng, with_chain_rng, sync_chain_rng
from .snapshot import Snapshot


class Chain:

    """Chain is a single level MCMC sampler. It is initialsed with a
    Posterior (which holds the model and the distributions, and returns
    Links), and a proposal (transition kernel).

    Attributes
    ----------
    posterior : tinyDA.Posterior
        A posterior responsible for communation between prior, likelihood
        and model. It also generates instances of tinyDA.Link (sample objects).
    proposal : tinyDA.Proposal
        Transition kernel for MCMC proposals.
    initial_parameters : numpy.ndarray
        Starting point for the MCMC sampler
    chain : list
        Samples ("Links") in the MCMC chain.
    accepted : list
        List of bool, signifying whether a proposal was accepted or not.
    failures : tinyDA.failures.FailureTracker
        Handles and records failed model evaluations.
    failed_evaluations : list
        A record of the failed model evaluations, see
        tinyDA.failures.FailureTracker.

    Methods
    -------
    sample(iterations)
        Runs the MCMC for the specified number of iterations.
    """

    @init_with_chain_rng
    def __init__(
        self,
        posterior,
        proposal,
        initial_parameters=None,
        on_model_failure="reject",
        max_consecutive_failures=3,
        max_initial_draws=10,
    ):
        """
        Parameters
        ----------
        posterior : tinyDA.Posterior
            A posterior responsible for communation between prior, likelihood
            and model. It also generates instances of tinyDA.Link (sample objects).
        proposal : tinyDA.Proposal
            Transition kernel for MCMC proposals.
        initial_parameters : numpy.ndarray, optional
            Starting point for the MCMC sampler, default is None (random draw
            from the prior).
        on_model_failure : str, optional
            What to do when a model evaluation fails. 'reject' (default)
            rejects the proposal, 'raise' raises tinyDA.ModelEvaluationError.
        max_consecutive_failures : int or None, optional
            With on_model_failure='reject', how many model evaluations may
            fail in a row before tinyDA.ConsecutiveFailuresError is raised.
            Default is 3. None means there is no limit.
        max_initial_draws : int, optional
            With on_model_failure='reject' and no initial_parameters, how
            many initial points to draw from the prior until the model
            evaluation works. Default is 10.
        rng_state : tuple or None, optional
            The state of the chain's own random number stream, in the format
            of np.random.get_state(). The chain then uses its own stream
            when it is built and sampled, and leaves the global numpy
            generator unchanged. Default is None, which uses the global
            numpy generator directly.
        """

        # internalise the posterior and the proposal
        self.posterior = posterior
        self.proposal = proposal

        # set up the handling of failed model evaluations.
        self.failures = FailureTracker(on_model_failure, max_consecutive_failures)

        # initialise a list, which holds the links.
        self.chain = []

        # initialise a list, which holds boolean acceptance values.
        self.accepted = []

        # create a link with the initial parameters (this will automatically
        # compute the model output, and the relevant probabilties). if no
        # initial parameters are given, they are drawn from the prior.
        self.initial_parameters, initial_link = create_initial_links(
            self.posterior.create_link,
            self.posterior.prior,
            initial_parameters,
            self.failures,
            max_initial_draws,
        )

        self.chain.append(initial_link)
        self.accepted.append(True)

        # setup the proposal
        _setup_for_chain(
            self.proposal, parameters=self.initial_parameters, posterior=self.posterior
        )

    @property
    def failed_evaluations(self):
        return self.failures.failed_evaluations

    @property
    def failed(self):
        """Whether the last call to sample() stopped early. The chain was
        then rolled back to its last complete iteration, and the error is
        in the attribute failure."""
        return getattr(self, "failure", None) is not None

    @with_chain_rng
    def sample(self, iterations, progressbar=True, callback=None):
        """
        Parameters
        ----------
        iterations : int
            Number of MCMC samples to generate.
        progressbar : bool, optional
            Whether to draw a progressbar, default is True.
        callback : callable or None, optional
            Called with the chain after each complete iteration, e.g. to
            save a checkpoint. The chain's random number stream
            (_rng_state) is up to date when it is called. Default is None.
        """

        # Set up a progressbar, if required.
        if progressbar:
            pbar = tqdm(range(iterations))
        else:
            pbar = range(iterations)

        # the chain has not failed (yet) in this call.
        self.failure = None

        # start the iteration
        try:
            for i in pbar:
                if progressbar:
                    pbar.set_description(
                        "Running chain, \u03b1 = %0.2f" % np.mean(self.accepted[-100:])
                        + _failure_description(self.failures)
                    )

                # run one iteration, which is rolled back if it does not finish.
                _run_iteration(self)

                if callback is not None:
                    sync_chain_rng(self)
                    callback(self)
        finally:
            # close the progressbar if it was initialised.
            if progressbar:
                pbar.close()

    def _iterate(self):
        # one iteration of the sampler, see sample().

        self.failures.iteration = len(self.chain)
        start_time = time.perf_counter()
        try:
            # draw a new proposal, given the previous parameters.
            proposal = self.proposal.make_proposal(self.chain[-1])

            # create a link from that proposal.
            proposal_link = self.posterior.create_link(proposal)

            # compute the acceptance probability, which is unique to
            # the proposal.
            alpha = self.proposal.get_acceptance(proposal_link, self.chain[-1])
            self.failures.success()

        # a failed model evaluation is rejected (or raised, depending on
        # the failure handling).
        except ModelEvaluationError as error:
            proposal_link = self.failures.failure(error, 0, start_time=start_time)
            alpha = 0

        # perform Metropolis adjustment.
        if np.random.random() < alpha:
            self.chain.append(proposal_link)
            self.accepted.append(True)
        else:
            self.chain.append(self.chain[-1])
            self.accepted.append(False)

        # adapt the proposal. if the proposal is set to non-adaptive,
        # this has no effect.
        self.proposal.adapt(
            parameters=self.chain[-1].parameters,
            parameters_previous=self.chain[-2].parameters,
            accepted=self.accepted,
        )


class DAChain:

    """DAChain is a two-level Delayed Acceptance sampler. It takes a coarse and
    a fine posterior as input, as well as a proposal, which applies to the
    coarse level only.

    Attributes
    ----------
    posterior_coarse : tinyDA.Posterior
        A "coarse" posterior responsible for communation between prior,
        likelihood and model. It also generates instances of tinyDA.Link
        (sample objects).
    posterior_fine : tinyDA.Posterior
        A "fine" posterior responsible for communation between prior,
        likelihood and model. It also generates instances of tinyDA.Link
        (sample objects).
    proposal : tinyDA.Proposal
        Transition kernel for coarse MCMC proposals.
    subchain_length : int
        The subchain length for the coarse chain.
    randomize_subchain_length : bool, optional
        Randomizes the subchain lengths, see e.g. Liu (2009). Sample to be promoted
        is drawn from uniform distribution, between 1 and subchain_length.
    initial_parameters : numpy.ndarray
        Starting point for the MCMC sampler
    chain_coarse : list
        Samples ("Links") in the coarse MCMC chain.
    accepted_coarse : list
        List of bool, signifying whether a coarse proposal was accepted or not.
    is_coarse : list
        List of bool, signifying whether a coarse link was generated by the
        coarse sampler or not.
    promoted_coarse : list
        List of coarse states ("Links") that are promoted to the fine chain
    subchain_lengths : list
        List of integers that correspond to the actual subchain length that was
        sampled randomly from a uniform distribution between 1 and subchain_length.
    chain_fine : list
        Samples ("Links") in the fine MCMC chain.
    accepted_fine : list
        List of bool, signifying whether a fine proposal was accepted or not.
    adaptive_error_model : str or None
        The adaptive error model, see e.g. Cui et al. (2019).
    bias : tinaDA.RecursiveSampleMoments
        A recursive Gaussian error model that computes the sample moments of
        the coarse bias.
    failures : tinyDA.failures.FailureTracker
        Handles and records failed model evaluations on both levels.
    failed_evaluations : list
        A record of the failed model evaluations, see
        tinyDA.failures.FailureTracker. The coarse level is level 0, the
        fine level is level 1.

    Methods
    -------
    sample(iterations)
        Runs the MCMC for the specified number of iterations.
    """

    @init_with_chain_rng
    def __init__(
        self,
        posterior_coarse,
        posterior_fine,
        proposal,
        subchain_length,
        randomize_subchain_length=False,
        initial_parameters=None,
        adaptive_error_model=None,
        store_coarse_chain=True,
        on_model_failure="reject",
        max_consecutive_failures=3,
        max_initial_draws=10,
    ):
        """
        Parameters
        ----------
        posterior_coarse : tinyDA.Posterior
            A "coarse" posterior responsible for communation between prior,
            likelihood and model.It also generates instances of tinyDA.Link
            (sample objects).
        posterior_fine : tinyDA.Posterior
            A "fine" posterior responsible for communation between prior,
            likelihood and model. It also generates instances of tinyDA.Link
            (sample objects).
        proposal : tinyDA.Proposal
            Transition kernel for coarse MCMC proposals.
        subchain_length : int
            The subchain length for the coarse chain.
        randomize_subchain_length : bool, optional
            Randomizes the subchain lengths, see e.g. Liu (2009). Sample to be promoted
            is drawn from uniform distribution, between 1 and subchain_length.
        initial_parameters : numpy.ndarray, optional
            Starting point for the MCMC sampler, default is None (random draw
            from prior).
        adaptive_error_model : str or None, optional
            The adaptive error model, see e.g. Cui et al. (2019). Default is
            None (no error model), options are 'state-independent' or
            'state-dependent'. If an error model is used, the likelihood MUST
            have a set_bias() method, use e.g. tinyDA.AdaptiveLogLike.
        store_coarse_chain : bool, optional
            Whether to store the coarse chain. Disable if the sampler is
            taking up too much memory. Default is True.
        on_model_failure : str, optional
            What to do when a model evaluation fails. 'reject' (default)
            rejects the proposal, 'raise' raises tinyDA.ModelEvaluationError.
        max_consecutive_failures : int or None, optional
            With on_model_failure='reject', how many model evaluations may
            fail in a row, on either level, before
            tinyDA.ConsecutiveFailuresError is raised. Default is 3. None
            means there is no limit.
        max_initial_draws : int, optional
            With on_model_failure='reject' and no initial_parameters, how
            many initial points to draw from the prior until the model
            evaluations work. Default is 10.
        rng_state : tuple or None, optional
            The state of the chain's own random number stream, see
            tinyDA.Chain. Default is None.
        """

        # internalise posteriors and the proposal
        self.posterior_coarse = posterior_coarse
        self.posterior_fine = posterior_fine
        self.proposal = proposal
        self.subchain_length = subchain_length
        self.randomize_subchain_length = randomize_subchain_length

        # set up lists to hold coarse and fine links, as well as acceptance
        # accounting
        self.chain_coarse = []
        self.accepted_coarse = []
        self.is_coarse = []
        self.promoted_coarse = []
        self.subchain_lengths = []

        self.chain_fine = []
        self.accepted_fine = []

        # set up the handling of failed model evaluations.
        self.failures = FailureTracker(on_model_failure, max_consecutive_failures)

        # create coarse and fine links with the initial parameters. if no
        # initial parameters are given, they are drawn from the prior.
        def create_initial_links_da(parameters):
            return (
                self.posterior_coarse.create_link(parameters),
                self.posterior_fine.create_link(parameters),
            )

        self.initial_parameters, (initial_coarse, initial_fine) = create_initial_links(
            create_initial_links_da,
            self.posterior_coarse.prior,
            initial_parameters,
            self.failures,
            max_initial_draws,
            level=None,
        )

        # append a link with the initial parameters to the coarse chain.
        self.chain_coarse.append(initial_coarse)
        self.accepted_coarse.append(True)
        self.is_coarse.append(False)
        # append a link with the initial parameters to promoted_coarse as well
        # to keep the length compatible with the fine chain
        self.promoted_coarse.append(self.chain_coarse[0])
        # append a link with the initial parameters to the fine chain.
        self.chain_fine.append(initial_fine)
        self.accepted_fine.append(True)

        # setup the proposal
        _setup_for_chain(
            self.proposal,
            parameters=self.initial_parameters,
            posterior=self.posterior_coarse,
        )

        # set the adaptive error model as an attribute.
        self.adaptive_error_model = adaptive_error_model

        # set up the adaptive error model.
        if self.adaptive_error_model is not None:
            # compute the difference between coarse and fine level.
            self.model_diff = (
                self.chain_fine[-1].model_output - self.chain_coarse[-1].model_output
            )

            if self.adaptive_error_model == "state-independent":
                # for the state-independent error model, the bias is
                # RecursiveSampleMoments, and the corrector is the mean
                # of all sampled differences.
                self.bias = RecursiveSampleMoments(
                    self.model_diff,
                    np.zeros((self.model_diff.shape[0], self.model_diff.shape[0])),
                )
                self.posterior_coarse.likelihood.set_bias(
                    self.bias.get_mu(), self.bias.get_sigma()
                )

            elif self.adaptive_error_model == "state-dependent":
                # for the state-dependent error model, the bias is
                # ZeroMeanRecursiveSampleMoments, and the corrector is
                # the last sampled difference.
                self.bias = ZeroMeanRecursiveSampleMoments(
                    np.zeros((self.model_diff.shape[0], self.model_diff.shape[0]))
                )
                self.posterior_coarse.likelihood.set_bias(
                    self.model_diff, self.bias.get_sigma()
                )
            else:
                raise ValueError(
                    "Adaptive error model can only be state-dependent, state-independent or None."
                )

            self.chain_coarse[-1] = self.posterior_coarse.update_link(
                self.chain_coarse[-1]
            )

        # set whether to store the coarse chain
        self.store_coarse_chain = store_coarse_chain

        if self.randomize_subchain_length:
            if self.subchain_length == 1:
                raise ValueError(
                    "Randomize subchain length requires a subchain_length > 1."
                )
            if not self.store_coarse_chain:
                raise ValueError(
                    "Randomize subchain length requires storing the coarse chain."
                )

        if self.randomize_subchain_length:
            # this private method returns np.random.randint(-self.subsampling_rate,0)
            self._get_proposal_index = self._get_random_proposal_index
        else:
            # this private method always returns -1
            self._get_proposal_index = self._get_fixed_proposal_index

    @with_chain_rng
    def sample(self, iterations, progressbar=True, callback=None):
        """
        Parameters
        ----------
        iterations : int
            Number of MCMC samples to generate.
        progressbar : bool, optional
            Whether to draw a progressbar, default is True.
        callback : callable or None, optional
            Called with the chain after each complete iteration, e.g. to
            save a checkpoint. The chain's random number stream
            (_rng_state) is up to date when it is called. Default is None.
        """

        # Set up a progressbar, if required.
        if progressbar:
            pbar = tqdm(range(iterations))
        else:
            pbar = range(iterations)

        # the chain has not failed (yet) in this call.
        self.failure = None

        # start the iteration
        try:
            for i in pbar:
                if progressbar:
                    pbar.set_description(
                        "Running chain, \u03b1_c = {0:.3f}, \u03b1_f = {1:.2f}".format(
                            np.mean(
                                self.accepted_coarse[-int(100 * self.subchain_length) :]
                            ),
                            np.mean(self.accepted_fine[-100:]),
                        )
                        + _failure_description(self.failures)
                    )

                # run one iteration, which is rolled back if it does not finish.
                _run_iteration(self)

                if callback is not None:
                    sync_chain_rng(self)
                    callback(self)
        finally:
            # close the progressbar if it was initialised.
            if progressbar:
                pbar.close()

    def _iterate(self):
        # one iteration of the sampler, see sample().

        self.failures.iteration = len(self.chain_fine)

        # run the coarse chain.
        self._sample_coarse()

        # pick the coarse link to promote, and the link the subchain started from.
        proposal_index = self._get_proposal_index()
        promoted_link = self.chain_coarse[proposal_index]
        start_link = self.chain_coarse[-(self.subchain_length + 1)]

        self.promoted_coarse.append(promoted_link) # append promoted sample, wether accepted or not
        self.subchain_lengths.append(proposal_index + self.subchain_length + 1)

        # if the promoted link is still the starting link, nothing was accepted
        # before the promoted step, so repeat the previous sample.
        if promoted_link is start_link:
            self.chain_fine.append(self.chain_fine[-1])
            self.accepted_fine.append(False)
            self.chain_coarse.append(start_link)
            self.accepted_coarse.append(False)
            self.is_coarse.append(False)

        else: # the promoted link has a different state than the last fine sample
            start_time = time.perf_counter()
            try:
                proposal_link_fine = self.posterior_fine.create_link(
                    promoted_link.parameters
                )

                # compute the delayed acceptance probability.
                if self.adaptive_error_model == "state-dependent":
                    alpha_2 = self._get_state_dependent_acceptance(
                        proposal_link_fine
                    )
                else:
                    alpha_2 = self._get_state_independent_acceptance(
                        proposal_link_fine
                    )
                self.failures.success()

            # a failed fine model evaluation is rejected (or raised,
            # depending on the failure handling).
            except ModelEvaluationError as error:
                proposal_link_fine = self.failures.failure(
                    error, 1, start_time=start_time
                )
                alpha_2 = 0

            # Perform Metropolis adjustment, and update the coarse chain
            # to restart from the previous accepted fine link.
            if np.random.random() < alpha_2:
                self.chain_fine.append(proposal_link_fine)
                self.accepted_fine.append(True)
                self.chain_coarse.append(promoted_link)
                self.accepted_coarse.append(True)
                self.is_coarse.append(False)
            else:
                self.chain_fine.append(self.chain_fine[-1])
                self.accepted_fine.append(False)
                self.chain_coarse.append(start_link)
                self.accepted_coarse.append(False)
                self.is_coarse.append(False)

        # update the adaptive error model.
        if self.adaptive_error_model is not None:
            self._update_error_model()

    def _sample_coarse(self):
        # remove everything except the latest coarse link, if the coarse
        # chain shouldn't be stored.
        if not self.store_coarse_chain:
            self.chain_coarse = [self.chain_coarse[-1]]

        # subsample the coarse model.
        for j in range(self.subchain_length):
            start_time = time.perf_counter()
            try:
                # draw a new proposal, given the previous parameters.
                proposal = self.proposal.make_proposal(self.chain_coarse[-1])

                # create a link from that proposal.
                proposal_link_coarse = self.posterior_coarse.create_link(proposal)

                # compute the acceptance probability, which is unique to
                # the proposal.
                alpha_1 = self.proposal.get_acceptance(
                    proposal_link_coarse, self.chain_coarse[-1]
                )
                self.failures.success()

            # a failed coarse model evaluation is rejected (or raised,
            # depending on the failure handling).
            except ModelEvaluationError as error:
                proposal_link_coarse = self.failures.failure(
                    error, 0, start_time=start_time
                )
                alpha_1 = 0

            # perform Metropolis adjustment.
            if np.random.random() < alpha_1:
                self.chain_coarse.append(proposal_link_coarse)
                self.accepted_coarse.append(True)
                self.is_coarse.append(True)
            else:
                self.chain_coarse.append(self.chain_coarse[-1])
                self.accepted_coarse.append(False)
                self.is_coarse.append(True)

            # adapt the proposal. if the proposal is set to non-adaptive,
            # this has no effect.
            self.proposal.adapt(
                parameters=self.chain_coarse[-1].parameters,
                parameters_previous=self.chain_coarse[-2].parameters,
                accepted=self.accepted_coarse,
            )

    @property
    def failed_evaluations(self):
        return self.failures.failed_evaluations

    @property
    def failed(self):
        """Whether the last call to sample() stopped early. The chain was
        then rolled back to its last complete iteration, and the error is
        in the attribute failure."""
        return getattr(self, "failure", None) is not None

    def _get_state_dependent_acceptance(self, proposal_link_fine):
        # compute the bias at the proposal.
        bias_next = (
            proposal_link_fine.model_output - self.promoted_coarse[-1].model_output
        )

        # create a throwaway link representing the reverse state.
        coarse_state_biased = self.posterior_coarse.update_link(
            self.chain_coarse[-(self.subchain_length + 1)], bias_next
        )

        # compute the move probabilities.
        if self.proposal.is_symmetric:
            q_x_y = q_y_x = 0
        else:
            q_x_y = self.proposal.get_q(self.chain_fine[-1], proposal_link_fine)
            q_y_x = self.proposal.get_q(proposal_link_fine, self.chain_fine[-1])

        # compute the state-dependent delayed acceptance probability.
        alpha_2 = np.exp(
            min(
                proposal_link_fine.posterior + q_y_x,
                coarse_state_biased.posterior + q_x_y,
            )
            - min(
                self.chain_fine[-1].posterior + q_x_y,
                self.promoted_coarse[-1].posterior + q_y_x,
            )
        )
        return alpha_2

    def _get_state_independent_acceptance(self, proposal_link_fine):
        # compute the state-independent delayed acceptance probability.
        alpha_2 = np.exp(
            proposal_link_fine.posterior
            - self.chain_fine[-1].posterior
            + self.chain_coarse[-(self.subchain_length + 1)].posterior
            - self.promoted_coarse[-1].posterior
        )
        return alpha_2

    def _update_error_model(self):
        if self.adaptive_error_model == "state-independent":
            # for the state-independent AEM, we simply update the
            # RecursiveSampleMoments with the difference between
            # the fine and coarse model output
            self.model_diff = (
                self.chain_fine[-1].model_output - self.chain_coarse[-1].model_output
            )

            self.bias.update(self.model_diff)

            # and update the likelihood in the coarse posterior.
            self.posterior_coarse.likelihood.set_bias(
                self.bias.get_mu(), self.bias.get_sigma()
            )

        elif self.adaptive_error_model == "state-dependent":
            # for the state-dependent error model, we want the
            # difference, corrected with the previous difference
            # to compute the error covariance.
            self.model_diff_corrected = self.chain_fine[-1].model_output - (
                self.chain_coarse[-1].model_output + self.model_diff
            )

            # and the "pure" model difference for the offset.
            self.model_diff = (
                self.chain_fine[-1].model_output - self.chain_coarse[-1].model_output
            )

            # update the ZeroMeanRecursiveSampleMoments with the
            # corrected difference.
            self.bias.update(self.model_diff_corrected)

            # and update the likelihood in the coarse posterior
            # with the "pure" difference.
            self.posterior_coarse.likelihood.set_bias(
                self.model_diff, self.bias.get_sigma()
            )
        self.chain_coarse[-1] = self.posterior_coarse.update_link(self.chain_coarse[-1])

    def _get_random_proposal_index(self):
        random_proposal_index = np.random.randint(-self.subchain_length, 0)
        return random_proposal_index

    def _get_fixed_proposal_index(self):
        return -1


class MLDAChain:

    """MLDAChain is a Multilevel Delayed Acceptance sampler. It takes a list of
    posteriors of increasing level as input, as well as a proposal, which
    applies to the coarsest level only.

    Attributes
    ----------
    posterior : tinyDA.Posterior
        The finest level posterior responsible for communation between
        prior, likelihood and model. It also generates instances of
        tinyDA.Link (sample objects).
    level : int
        The (numeric) level of the finest level sampler,
    proposal : tinyDA.MLDA
        MLDA transition kernel for the next-coarser MCMC proposals.
    subchain_length : int
        The subchain length for the next-coarser chain.
    randomize_subchain_length : bool, optional
        Randomizes the subchain lengths, see e.g. Liu (2009). Sample to be promoted
        is drawn from uniform distribution, between 1 and subchain_length.
        Default is False.
    initial_parameters : numpy.ndarray
        Starting point for the MCMC sampler
    chain : list
        Samples ("Links") in the finest level MCMC chain.
    accepted : list
        List of bool, signifying whether a proposal was accepted or not.
    adaptive_error_model : str or None
        The adaptive error model, see e.g. Cui et al. (2019).
    bias : tinaDA.RecursiveSampleMoments
        A recursive Gaussian error model that computes the sample moments
        of the next-coarser bias.
    failures : tinyDA.failures.FailureTracker
        Handles and records failed model evaluations on all levels.
    failed_evaluations : list
        A record of the failed model evaluations, see
        tinyDA.failures.FailureTracker. The coarsest level is level 0.

    Methods
    -------
    sample(iterations)
        Runs the MCMC for the specified number of iterations.
    """

    @init_with_chain_rng
    def __init__(
        self,
        posteriors,
        proposal,
        subchain_lengths,
        randomize_subchain_length=False,
        initial_parameters=None,
        adaptive_error_model=None,
        store_coarse_chain=True,
        on_model_failure="reject",
        max_consecutive_failures=3,
        max_initial_draws=10,
    ):
        """
        Parameters
        ----------
        posteriors : list
            List of instances of tinyDA.Posterior, in increasing order.
        proposal : tinyDA.Proposal
            Transition kernel for coarsest MCMC proposals.
        subchain_lengths : list
            List of subchain lengths. It must have length
            len(posteriors) - 1, in increasing order.
        initial_parameters : numpy.ndarray, optional
            Starting point for the MCMC sampler, default is None (random
            draw from prior).
        adaptive_error_model : str or None, optional
            The adaptive error model, see e.g. Cui et al. (2019). Default
            is None (no error model), options are 'state-independent' or
            'state-dependent'. If an error model is used, the likelihood
            MUST have a set_bias() method, use e.g. tinyDA.AdaptiveLogLike.
        store_coarse_chain : bool, optional
            Whether to store the coarse chains. Disable if the sampler is
            taking up too much memory. Default is True.
        randomize_subchain_length : bool, optional
            Randomizes the subchain lengths, see e.g. Liu (2009). Sample to be promoted
            is drawn from uniform distribution, between 1 and subchain_length.
            Default is False.
        on_model_failure : str, optional
            What to do when a model evaluation fails. 'reject' (default)
            rejects the proposal, 'raise' raises tinyDA.ModelEvaluationError.
        max_consecutive_failures : int or None, optional
            With on_model_failure='reject', how many model evaluations may
            fail in a row, on any level, before
            tinyDA.ConsecutiveFailuresError is raised. Default is 3. None
            means there is no limit.
        max_initial_draws : int, optional
            With on_model_failure='reject' and no initial_parameters, how
            many initial points to draw from the prior until the model
            evaluations on all levels work. Default is 10.
        rng_state : tuple or None, optional
            The state of the chain's own random number stream, see
            tinyDA.Chain. Default is None.
        """

        # internalise the finest posterior and set the level.
        self.posterior = posteriors[-1]
        self.level = len(posteriors) - 1

        # set the current level subchain length.
        self.subchain_length = subchain_lengths[-1]

        # initialise a list, which holds the links.
        self.chain = []

        # initialise a list, which holds boolean acceptance values.
        self.accepted = []

        # set up the handling of failed model evaluations, shared by all levels.
        self.failures = FailureTracker(on_model_failure, max_consecutive_failures)

        # set the adative error model as an attribute.
        self.adaptive_error_model = adaptive_error_model

        # set whether to store the coarse chain
        self.store_coarse_chain = store_coarse_chain

        # set wether to randomize subchain lengths
        self.randomize_subchain_length = randomize_subchain_length

        # check wether chain initialisation settings are compatible
        if self.randomize_subchain_length:
            if any(length == 1 for length in subchain_lengths):
                raise ValueError(
                    "Randomize subchain length requires all subchain_lengths > 1."
                )
            if not self.store_coarse_chain:
                raise ValueError(
                    "Randomize subchain length requires storing the coarse chain."
                )        

        # create a link with the initial parameters on this level, and set
        # the effective proposal to MLDA, which runs on the next-coarser level
        # and creates the initial links there. if no initial parameters are
        # given, they are drawn from the prior, until the evaluations on all
        # levels work.
        def create_initial_links_mlda(parameters):
            link = self.posterior.create_link(parameters)
            mlda_proposal = MLDA(
                posteriors[:-1],
                proposal,
                subchain_lengths[:-1],
                parameters,
                self.adaptive_error_model,
                self.store_coarse_chain,
                self.randomize_subchain_length,
                self.failures,
            )
            return link, mlda_proposal

        self.initial_parameters, (initial_link, self.proposal) = create_initial_links(
            create_initial_links_mlda,
            self.posterior.prior,
            initial_parameters,
            self.failures,
            max_initial_draws,
            level=None,
        )

        # append the initial link.
        self.chain.append(initial_link)
        self.accepted.append(True)

        # set up the adaptive error model.
        if self.adaptive_error_model is not None:
            # compute the difference between coarse and fine level.
            self.model_diff = (
                self.chain[-1].model_output - self.proposal.chain[-1].model_output
            )

            # set up the state-independent adaptive error model.
            if self.adaptive_error_model == "state-independent":
                # for the state-independent error model, the bias is
                # RecursiveSampleMoments, and the corrector is the mean
                # of all sampled differences.
                self.bias = RecursiveSampleMoments(
                    self.model_diff,
                    np.zeros((self.model_diff.shape[0], self.model_diff.shape[0])),
                )
                self.proposal.posterior.likelihood.set_bias(
                    self.bias.get_mu(), self.bias.get_sigma()
                )

            # state-dependent error model has not been implemented, since
            # it may not be ergodic.
            elif self.adaptive_error_model == "state-dependent":
                pass
            else:
                raise ValueError(
                    "Adaptive error model can only be state-dependent, state-independent or None."
                )
            # update the first coarser link with the adaptive error model.
            self.proposal.chain[-1] = self.proposal.posterior.update_link(
                self.proposal.chain[-1]
            )

            # collect biases in a list.
            self.biases = [self.bias]

            # pass the bias models to the next-coarser level.
            self.proposal.setup_adaptive_error_model(self.biases)

    @property
    def failed_evaluations(self):
        return self.failures.failed_evaluations

    @property
    def failed(self):
        """Whether the last call to sample() stopped early. The chain was
        then rolled back to its last complete iteration, and the error is
        in the attribute failure."""
        return getattr(self, "failure", None) is not None

    @with_chain_rng
    def sample(self, iterations, progressbar=True, callback=None):
        """
        Parameters
        ----------
        iterations : int
            Number of MCMC samples to generate.
        progressbar : bool, optional
            Whether to draw a progressbar, default is True.
        callback : callable or None, optional
            Called with the chain after each complete iteration, e.g. to
            save a checkpoint. The chain's random number stream
            (_rng_state) is up to date when it is called. Default is None.
        """

        # Set up a progressbar, if required.
        if progressbar:
            pbar = tqdm(range(iterations))
        else:
            pbar = range(iterations)

        # the chain has not failed (yet) in this call.
        self.failure = None

        # start the iteration
        try:
            for i in pbar:
                if progressbar:
                    pbar.set_description(
                        "Running chain, \u03b1 = %0.2f" % np.mean(self.accepted[-100:])
                        + _failure_description(self.failures)
                    )

                # run one iteration, which is rolled back if it does not finish.
                _run_iteration(self)

                if callback is not None:
                    sync_chain_rng(self)
                    callback(self)
        finally:
            # close the progressbar if it was initialised.
            if progressbar:
                pbar.close()

    def _iterate(self):
        # one iteration of the sampler, see sample().

        self.failures.iteration = len(self.chain)

        # remove everything except the latest coarse link, if the coarse
        # chain shouldn't be stored.
        if not self.store_coarse_chain:
            self.proposal._reset_chain()

        # draw a new proposal, given the previous parameters.
        self.proposal.make_proposal(self.subchain_length)

        promoted_link = self.proposal.promoted[-1]
        start_link = self.proposal.chain[-(self.subchain_length + 1)]

        # if nothing was accepted before the promoted step, repeat the previous sample.
        if promoted_link is start_link:
            self.chain.append(self.chain[-1])
            self.accepted.append(False)

        else:
            start_time = time.perf_counter()
            try:
                # create a link from the promoted parameters.
                proposal_link = self.posterior.create_link(
                    promoted_link.parameters
                )

                # compute the MLDA acceptance probability, using the promoted
                # link (not the last link of the subchain) as the coarse proposal.
                alpha = self.proposal.get_acceptance(
                    proposal_link,
                    self.chain[-1],
                    promoted_link,
                    start_link,
                )
                self.failures.success()

            # a failed model evaluation is rejected (or raised, depending
            # on the failure handling).
            except ModelEvaluationError as error:
                proposal_link = self.failures.failure(
                    error, self.level, start_time=start_time
                )
                alpha = 0

            # perform Metropolis adjustment.
            if np.random.random() < alpha:
                self.chain.append(proposal_link)
                self.accepted.append(True)
            else:
                self.chain.append(self.chain[-1])
                self.accepted.append(False)

        # make sure the next-coarser level is aligned.
        self.proposal.align_chain(self.chain[-1].parameters, self.accepted[-1])

        # apply the adaptive error model.
        if self.adaptive_error_model is not None:
            # compute the difference between coarse and fine level.
            if self.accepted[-1]:
                self.model_diff = (
                    self.chain[-1].model_output
                    - self.proposal.chain[-1].model_output
                )

            # update the state-independent adaptive error model.
            if self.adaptive_error_model == "state-independent":
                # for the state-independent error model, the bias is
                # RecursiveSampleMoments, and the corrector is the mean
                # of all sampled differences.
                self.bias.update(self.model_diff)
                self.proposal.posterior.likelihood.set_bias(
                    self.bias.get_mu(), self.bias.get_sigma()
                )

            # state-dependent error model has not been implemented.
            elif self.adaptive_error_model == "state-dependent":
                pass

            # update the latest coarser link with the adaptive error model.
            self.proposal.chain[-1] = self.proposal.posterior.update_link(
                self.proposal.chain[-1]
            )


def _failure_description(failures):
    # a short note on failed model evaluations for the progressbar.
    if failures.n_failed == 0:
        return ""
    return ", failed = {}".format(failures.n_failed)


def _run_iteration(chain):
    # runs one iteration of a chain. if the iteration does not finish (a
    # model evaluation failed and could not be rejected, or the process was
    # interrupted), the chain is rolled back to its state at the start of
    # the iteration, i.e. after its last complete iteration, and the error
    # is passed on.
    snapshot = Snapshot(chain)
    try:
        chain._iterate()
    except BaseException as error:
        snapshot.restore()
        chain.failure = error
        raise
