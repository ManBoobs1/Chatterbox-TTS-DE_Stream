import uuid
from typing import Any, Dict, AsyncGenerator, Callable, Awaitable, Optional
import asyncio
import time
from contextlib import asynccontextmanager
from chatterbox_vllm.common.definitions.scheduler import QueuedRequest, TaskState
from chatterbox_vllm.common.logging.logger import setup_logger


# Sentinel pushed into a sequence's queue by ``_process_generator`` to signal
# "this generator has produced its final item". The consumer in
# ``_yield_ordered_outputs`` checks for ``is _END_OF_STREAM`` (identity, not
# equality) before advancing to the next sequence.
_END_OF_STREAM = object()


class TwoPhaseScheduler:
    """Two-phase asynchronous task scheduler with parallel processing support.
    
    This scheduler implements a two-phase processing model where tasks are first
    processed sequentially (phase 1) and then in parallel (phase 2) with controlled
    concurrency. It's particularly suited for tasks that require initial setup
    followed by parallel execution, such as text-to-speech generation.

    Features:
        - Controlled concurrency for parallel processing
        - Request timeout management
        - Ordered output collection from parallel generators
        - Error handling and cleanup
        - Resource management with automatic cleanup

    Attributes:
        second_phase_concurrency (int): Maximum number of parallel phase 2 tasks.
        request_timeout (float): Maximum time allowed for a complete request.
        generator_timeout (float): Maximum time allowed between generator yields.
    """

    def __init__(
            self,
            second_phase_concurrency: int = 10,
            request_timeout: float = None,
            generator_timeout: float = None
    ):
        """Initialize the scheduler.

        Args:
            second_phase_concurrency (int, optional): Maximum parallel phase 2 tasks.
                Defaults to 10.
            request_timeout (float, optional): Request timeout in seconds.
                Defaults to None (no timeout).
            generator_timeout (float, optional): Generator timeout in seconds.
                Defaults to None (no timeout).
        """
        # Core configuration
        self.second_phase_concurrency = second_phase_concurrency
        self.request_timeout = request_timeout
        self.generator_timeout = generator_timeout
        self.logger = setup_logger(__file__)

        # State management
        self.is_running = False
        self.request_queue = None
        self.active_requests = {}
        self.queue_processor_tasks = []
        self.cancel_warning_issued = False

        # Concurrency controls
        self.second_phase_sem = None
        self.active_generator_count = 0
        self.generator_count_lock = asyncio.Lock()
        self.cleanup_lock = asyncio.Lock()

    async def start(self):
        """Start the scheduler.
        
        Initializes queues, semaphores, and worker tasks. This method is
        idempotent and safe to call multiple times.
        """
        if self.is_running:
            return

        self.request_queue = asyncio.Queue()
        self.second_phase_sem = asyncio.Semaphore(self.second_phase_concurrency)
        self.is_running = True
        self.queue_processor_tasks = [
            asyncio.create_task(self._process_queue())
            for _ in range(self.second_phase_concurrency)
        ]

    async def _process_queue(self):
        """Process requests from the queue continuously.
        
        This is a worker task that runs continuously while the scheduler is active,
        processing requests as they arrive in the queue.
        """
        while self.is_running:
            try:
                request = await self.request_queue.get()
                if request.state == TaskState.QUEUED:
                    async with self._request_lifecycle(request.id):
                        self.active_requests[request.id] = request
                        await self._process_request(request)
            except asyncio.CancelledError:
                if not self.cancel_warning_issued:
                    self.logger.warning("Queue processing task cancelled")
                    self.cancel_warning_issued = True
                break
            except Exception as e:
                self.logger.error(f"Queue processing error: {e}")
                await asyncio.sleep(1)

    @asynccontextmanager
    async def _request_lifecycle(self, request_id: str):
        """Manage the lifecycle of a request.

        Context manager that ensures proper cleanup of request resources,
        even if processing fails.

        Args:
            request_id (str): ID of the request to manage.
        """
        try:
            yield
        finally:
            async with self.cleanup_lock:
                self.active_requests.pop(request_id, None)

    async def _process_request(self, request: QueuedRequest):
        """Process a request through both phases.

        Handles the complete lifecycle of a request, including both phases
        of processing and error handling.

        Args:
            request (QueuedRequest): Request to process.
        """
        try:
            self.logger.info(f"Starting request {request.id}")
            # Phase 1: Initial processing
            await self._handle_first_phase(request)

            # Phase 2: Parallel processing
            await self._handle_second_phase(request)

            if not request.error:
                request.state = TaskState.COMPLETED
                self.logger.info(f"Request {request.id} completed")

        except Exception as e:
            request.error = e
            request.state = TaskState.FAILED
            self.logger.error(f"Request {request.id} failed: {e}")
        finally:
            request.completion_event.set()

    async def _handle_first_phase(self, request: QueuedRequest):
        """Execute the first phase of request processing.

        This phase typically involves setup and preparation for parallel processing.
        It runs sequentially and its results are used to configure phase 2.

        Args:
            request (QueuedRequest): Request to process.

        Raises:
            TimeoutError: If processing exceeds request_timeout.
        """
        request.state = TaskState.PROCESSING_FIRST
        try:
            request.first_phase_result = await asyncio.wait_for(
                request.first_fn(request.input),
                timeout=self.request_timeout
            )
            request.generators_count = len(request.first_phase_result.get('parallel_inputs', []))
            # One asyncio.Queue per parallel generator. Replaces the legacy
            # `(item, event)` buffer + `asyncio.sleep(0.01)` polling loop —
            # consumer wakes up immediately on .put().
            request.sequence_queues = {
                i: asyncio.Queue() for i in range(request.generators_count)
            }
            request.state = TaskState.PROCESSING_SECOND
        except asyncio.TimeoutError:
            raise TimeoutError(f"First phase timeout after {self.request_timeout}s")
        finally:
            # Unblock any consumer in ``_yield_ordered_outputs`` that has been
            # awaiting ``phase_one_ready`` since the request was queued. Even
            # if phase 1 raised, the consumer needs to wake up so the error
            # in ``request.error`` (set in ``_process_request``) propagates.
            request.phase_one_ready.set()

    async def _handle_second_phase(self, request: QueuedRequest):
        """Execute the second phase of request processing.

        This phase runs multiple generators in parallel, with controlled concurrency.
        It manages the lifecycle of all parallel tasks and handles timeouts.

        Args:
            request (QueuedRequest): Request to process.

        Raises:
            TimeoutError: If processing exceeds request_timeout.
        """
        parallel_inputs = request.first_phase_result.get('parallel_inputs', [])
        generator_tasks = [
            asyncio.create_task(self._process_generator(request, gen_input, idx))
            for idx, gen_input in enumerate(parallel_inputs)
        ]

        try:
            await asyncio.wait_for(
                asyncio.gather(*generator_tasks, return_exceptions=True),
                timeout=self.request_timeout
            )
        except asyncio.TimeoutError:
            for task in generator_tasks:
                if not task.done():
                    task.cancel()
            raise TimeoutError(f"Second phase timeout after {self.request_timeout}s")

    async def _process_generator(
            self,
            request: QueuedRequest,
            generator_input: Any,
            sequence_idx: int,
    ):
        """Process a single generator in the second phase.

        Pulls items from the user-supplied async generator and pushes them
        into ``request.sequence_queues[sequence_idx]``. Always pushes the
        ``_END_OF_STREAM`` sentinel on exit (success, error, or cancel) so
        the consumer in ``_yield_ordered_outputs`` doesn't hang.
        """
        queue = request.sequence_queues[sequence_idx]
        async with self.second_phase_sem:
            async with self.generator_count_lock:
                self.active_generator_count += 1
            try:
                generator = request.second_fn(generator_input)
                while True:
                    try:
                        item = await asyncio.wait_for(
                            generator.__anext__(),
                            timeout=self.generator_timeout,
                        )
                    except StopAsyncIteration:
                        self.logger.debug(
                            f"Generator {sequence_idx} completed for request {request.id}"
                        )
                        break
                    except asyncio.TimeoutError:
                        raise TimeoutError(
                            f"Generator {sequence_idx} timed out"
                        )
                    await queue.put(item)
            except asyncio.CancelledError:
                self.logger.warning(
                    f"Generator {sequence_idx} cancelled for request {request.id}"
                )
                raise
            except Exception as e:
                self.logger.error(
                    f"Generator {sequence_idx} failed for request {request.id}: {e}"
                )
                if request.error is None:
                    request.error = e
            finally:
                # Always wake up the consumer — even on cancel/exception —
                # so it can observe the request.error and propagate.
                await queue.put(_END_OF_STREAM)
                async with self.generator_count_lock:
                    self.active_generator_count -= 1
                    request.completed_generators += 1

    async def _yield_ordered_outputs(self, request: QueuedRequest) -> AsyncGenerator[Any, None]:
        """Yield items from all sequence queues in order.

        For each sequence in ascending index, drain its queue until we see
        the ``_END_OF_STREAM`` sentinel, then advance. Uses
        ``asyncio.wait_for(queue.get(), ...)`` so the consumer blocks
        cooperatively until an item arrives — no polling.

        Raises:
            TimeoutError: If the generator goes silent for longer than
                ``generator_timeout`` (no item arrived within the budget).
            Exception: Whatever the upstream generator raised, surfaced
                via ``request.error``.
        """
        # ``run()`` starts consuming this generator immediately, before
        # phase 1 populates ``generators_count`` / ``sequence_queues``.
        # Wait until phase 1 either succeeds (queues populated) or fails
        # (error stashed in request.error). Bounded by request_timeout.
        try:
            if self.request_timeout is not None:
                await asyncio.wait_for(
                    request.phase_one_ready.wait(),
                    timeout=self.request_timeout,
                )
            else:
                await request.phase_one_ready.wait()
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"Phase 1 did not complete within {self.request_timeout}s"
            )
        if request.error is not None:
            raise request.error
        for current_index in range(request.generators_count):
            queue = request.sequence_queues.get(current_index)
            if queue is None:
                continue
            while True:
                try:
                    if self.generator_timeout is not None:
                        item = await asyncio.wait_for(
                            queue.get(), timeout=self.generator_timeout,
                        )
                    else:
                        item = await queue.get()
                except asyncio.TimeoutError:
                    raise TimeoutError(
                        f"Timeout waiting for item in sequence {current_index}"
                    )
                if item is _END_OF_STREAM:
                    break
                yield item
            # Surface any error the generator stashed before reaching the
            # sentinel. We propagate after draining what was emitted.
            if request.error is not None:
                raise request.error

    async def run(
            self,
            inputs: Any,
            first_phase_fn: Callable[[Any], Awaitable[Any]],
            second_phase_fn: Callable[[Dict], AsyncGenerator],
            request_id: str = None,
    ) -> AsyncGenerator[Any, None]:
        """Run a two-phase processing task.

        This is the main entry point for task execution. It creates a new request,
        queues it for processing, and yields results in sequence order.

        Args:
            inputs (Any): Input data for processing.
            first_phase_fn (Callable[[Any], Awaitable[Any]]): Function for phase 1.
            second_phase_fn (Callable[[Dict], AsyncGenerator]): Function for phase 2.
            request_id (str, optional): Custom request ID. Defaults to None.

        Yields:
            Any: Processing results in sequence order.

        Example:
            >>> async for result in scheduler.run(
            ...     inputs=text,
            ...     first_phase_fn=prepare_text,
            ...     second_phase_fn=generate_speech
            ... ):
            ...     process_result(result)
        """
        if not self.is_running:
            await self.start()

        request = QueuedRequest(
            id=request_id,
            input=inputs,
            first_fn=first_phase_fn,
            second_fn=second_phase_fn
        )

        await self.request_queue.put(request)

        try:
            async for item in self._yield_ordered_outputs(request):
                yield item

            await asyncio.wait_for(
                request.completion_event.wait(),
                timeout=self.request_timeout
            )
            if request.error:
                raise request.error

        finally:
            async with self.cleanup_lock:
                self.active_requests.pop(request.id, None)

    async def shutdown(self):
        self.is_running = False

        for task in self.queue_processor_tasks:
            if task and not task.done():
                task.cancel()

        await asyncio.gather(*self.queue_processor_tasks, return_exceptions=True)

        if self.active_requests:
            await asyncio.gather(
                *(request.completion_event.wait() for request in self.active_requests.values()),
                return_exceptions=True
            )
