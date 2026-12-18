"""Read the first policy observation with the frozen clean-only RGB edge gate."""

from v456_instruction_matched_edge_gate import probe as reference


class FirstObservationGate:
    def __init__(self):
        plan = reference.read(reference.PLAN)
        calibration = reference.read(reference.CAL)
        assert calibration['plan'] == reference.sha(reference.PLAN)
        assert calibration['only_original_clean']
        self.threshold = calibration['threshold']
        split = reference.read(reference.edge.SPLIT)
        assert plan['repo'] == split['repo_id']
        train = {row['episode_index']: row for row in split['episodes'] if row['split'] == 'train'}
        self.banks = {}
        for task in range(10):
            samples = [row['episode'] for row in plan['train'] if row['task'] == task]
            assert len(samples) == len(set(samples)) == 6
            assert all(train[i]['task_index'] == task for i in samples)
            instructions = {train[i]['instruction'] for i in samples}
            assert len(instructions) == 1
            instruction = instructions.pop()
            assert instruction not in self.banks
            for episode in samples:
                for view in reference.edge.VIEWS:
                    path = reference.edge.path_for(plan['repo'], episode, view)
                    assert reference.sha(path) == plan['sources'][str(path)]
            frames = [reference.edge.frames(plan['repo'], episode) for episode in samples]
            profiles = tuple(reference.edge.profile([pair[view] for pair in frames]) for view in range(2))
            self.banks[instruction] = (task, profiles)
        self.reset()

    def reset(self):
        self.decision = None

    def evaluate(self, observation):
        instruction = observation.instruction
        if self.decision is None:
            task, profiles = self.banks[instruction]
            scores = reference.score((observation.image, observation.wrist_image), profiles)
            self.decision = dict(instruction=instruction, reference_task=task, **scores,
                                 active=scores['weakest'] < self.threshold)
        assert self.decision['instruction'] == instruction
        return self.decision.copy()
