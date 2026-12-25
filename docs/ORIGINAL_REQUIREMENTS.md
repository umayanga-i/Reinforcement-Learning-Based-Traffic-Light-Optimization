# Project: Emergency-Aware Deep Q-Learning for Traffic Light Optimization 

## 1. Role and objective 

Act as a senior Python developer, reinforcement learning engineer, and intelligent transportation systems researcher. 

I want you to develop a complete, functional, and reproducible traffic light optimization project based on the following existing 
reference folder 

The objective is to extend the existing Deep Q-Learning (DQN) traffic signal controller to incorporate emergency vehicle detection and safe priority handling. 

The upgraded system must learn to optimize traffic signal timings under changing traffic conditions while minimizing: 

1. Average waiting time for normal vehicles. 

2. Average queue length at the intersection. 

3. Waiting time experienced by emergency vehicles. 

Emergency vehicles must receive stronger priority in the reinforcement learning reward function and must also benefit from a safe emergency signal preemption mechanism. 

The completed project must include all source code, SUMO configuration files, training scripts, testing scripts, fixed-time baseline implementation, experimental evaluation tools, data exports, and visualization scripts. 

Do not provide pseudocode or incomplete code snippets. Deliver a complete working implementation. 

## 2. Reference repository and existing architecture 

First, inspect the ENTIRE reference repository before making any changes. 

Pay particular attention to: 

- generator.py 

- model.py 

- memory.py 

- training_main.py 

- training_simulation.py 

- testing_main.py 

- testing_simulation.py 

- training_settings.ini 

- testing_settings.ini 

- visualization.py 

- utils.py 

- All files inside the intersection and models directories. 

Understand how the existing implementation works before modifying it. 

### Architecture to preserve 

Retain the original project’s: 

- Four-way intersection geometry. 

- Existing SUMO road network and lane configuration. 

- Vehicle movement and route structure, adapting them only where necessary. 

- SUMO and TraCI integration. 

- TensorFlow/Keras DQN implementation. 

- Experience replay mechanism. 

- Neural network-based Q-value prediction. 

- Training and testing workflow. 

- Model saving and loading functionality. 

- Existing visualization functionality where useful. 

The original repository uses a four-action traffic signal controller. Preserve the existing action-to-signal-phase mapping wherever compatible with the network. 

Do not unnecessarily redesign the intersection or replace its geometry with a simpler intersection. 

You may reorganize or refactor the Python implementation where necessary to introduce clean, reusable modules. 

### Important 

This project must continue using Deep Q-Learning, NOT conventional tabular Q-learning. 

The neural network must learn the relationship between the expanded traffic state and available signal-control actions. 

You may improve the original DQN implementation with a target network, better experience replay handling, and other justified stability improvements, but document important architectural changes. 

## 3. Emergency vehicle generation 

Introduce emergency vehicles into the existing traffic generation system. 

For this project, an emergency vehicle is a special vehicle category that represents any type of real-world emergency vehicle. There is no need to create separate ambulance, fire engine, and police vehicle categories. 

### Generation requirements 

- Each generated vehicle must independently have a configurable probability of being classified as an emergency vehicle. 

- Set the default emergency vehicle probability to **0.005 (0.5%)** . 

- The probability must be configurable through the scenario configuration. 

- Emergency vehicles should be generated randomly throughout the simulation. 

- Emergency vehicles should be distributed across all four approaches. 

- Their destinations and movements should follow the existing route generation logic. 

- Both normal and emergency vehicles must use valid routes through the existing SUMO network. 

Create a separate SUMO vehicle type or another reliable identification mechanism for emergency vehicles. 

Use a consistent vehicle type identifier, such as emergency_vehicle, which can be detected through TraCI. 

Do not unintentionally introduce special SUMO vehicle permissions or automatic priority behaviour that would bypass the custom emergency control mechanism. Vehicle classification must be explicitly handled by our controller. 

All emergency vehicle IDs, departure times, approaches, destinations, and classifications must be reproducible using random seeds. 

The emergency probability should remain configurable so that different emergency traffic frequencies can be investigated in future experiments. 

## 4. Traffic scenarios 

The system must support diverse traffic scenarios to evaluate the agent under different conditions. 

Implement the following scenario categories: 

### A. Traffic demand 

1. Low traffic demand. 

2. Moderate traffic demand. 

3. High traffic demand. 

Use the original repository’s traffic generation configuration as a reference when defining the demand levels. 

Allow the number of generated vehicles and traffic arrival distributions to be configured. 

### B. Traffic distribution 

Support: 

- Symmetric traffic: approximately balanced traffic across the four approaches. 

- Asymmetric traffic: one or more approaches experience considerably higher demand than the others. 

Create configurable approach-wise traffic demand distributions. 

### C. Emergency vehicle traffic 

All scenarios should support the default 0.5% emergency vehicle generation probability. 

### D. Reproducibility 

Traffic generation must be deterministic for a given scenario seed. 

The same seed and scenario configuration must always produce the same: 

- Vehicle IDs. 

- Departure times. 

- Origins and destinations. 

- Departure lanes. 

- Vehicle classifications. 

Precompute random attributes such as departure lanes instead of relying unnecessarily on independent runtime random selections. 

Generate the complete scenario route file once and reuse it for both traffic controllers during comparative testing. 

Do not independently generate traffic for the two controllers. 

## 5. DQN state representation 

Expand the existing DQN state representation to incorporate emergency vehicle information. 

The agent should have access to sufficient information to make informed decisions about normal traffic and emergency vehicle priority. 

Include the following state information: 

### Normal traffic information 

- Vehicle occupancy in the incoming lanes, retaining the existing repository’s lanecell representation where appropriate. 

- Queue length for each incoming approach. 

- Current active green phase. 

- Current green phase duration or elapsed green time. 

### Emergency vehicle information 

- Whether an emergency vehicle is approaching the intersection. 

- The approach from which the emergency vehicle is approaching. 

- The approximate distance of the emergency vehicle from the stop line. 

- Whether an emergency vehicle is currently waiting at a red signal. 

- The presence of multiple emergency vehicles, where applicable. 

Emergency vehicle information must be incorporated into the actual neural network input, not merely collected for reporting. 

Use normalized or discretized values where appropriate to keep the state representation manageable. 

Ensure that the DQN input dimension is updated correctly throughout training, model saving, and testing. 

Clearly document the final state vector and its individual components. 

## 6. DQN action selection and traffic signal control 

Retain the existing four-action signal phase structure, subject to verification against the actual SUMO network and signal program. 

The agent must learn which signal phase should be activated based on the observed traffic conditions. 

Signal timings must be configurable. 

Introduce appropriate minimum and maximum green durations where required. 

Signal transitions must respect the actual intersection’s movement conflicts. 

### Signal safety requirements 

Implement a signal phase management mechanism that enforces: 

- Minimum green duration. 

- Maximum green duration. 

- Yellow light transition. 

- All-red clearance interval. 

- No simultaneous activation of conflicting movements. 

The DQN must never directly bypass the safety mechanism. 

All signal changes must be executed through a validated signal transition manager. 

## 7. Safe emergency vehicle priority mechanism 

This is a major feature of the upgraded system. 

Implement an emergency vehicle detection and priority mechanism that operates alongside the DQN controller. 

### Required behaviour 

1. Continuously monitor approaching vehicles using TraCI. 

2. Identify emergency vehicles using their vehicle type or classification. 

3. Determine their approach and approximate distance from the intersection. 

4. Determine whether the emergency vehicle currently has a green or red signal. 

5. When necessary, request priority for its approach. 

6. Safely transition the signal to the appropriate emergency vehicle phase. 

7. Allow the emergency vehicle to pass through the intersection. 

8. Detect when the emergency vehicle has cleared the intersection. 

9. Return control to normal adaptive traffic optimization. 

### Safety constraints 

Emergency priority must NEVER cause conflicting traffic movements to receive green simultaneously. 

When an emergency vehicle approaches an approach currently facing red, the controller must: 

- Complete the current green phase according to the applicable safety rules. 

- Transition through yellow. 

- Apply the required all-red clearance interval. 

- Activate the emergency vehicle’s compatible green phase. 

If an emergency vehicle is already approaching an active compatible green phase, unnecessary phase switching should be avoided. 

Handle multiple emergency vehicles approaching from different directions using a clearly defined priority policy. The policy must consider safe movement compatibility and avoid unsafe conflicting green phases. 

After the emergency vehicle has cleared the intersection, resume normal DQN-controlled traffic optimization. 

Prevent repeated unnecessary switching and avoid indefinitely starving normal traffic. 

Make detection distance, minimum green time, yellow duration, all-red duration, and any emergency hold or clearance settings configurable. 

The same safe emergency preemption mechanism must also be available to the fixed-time baseline controller so the primary comparison isolates the performance of adaptive versus fixed-time signal control. 

## 8. Reward function 

Modify the original DQN reward function to incorporate three main reward components. 

Component 1: Normal vehicle waiting-time penalty 

Penalize the waiting time accumulated by normal vehicles. 

The agent should learn to minimize delays experienced by ordinary traffic. 

Component 2: Queue-length penalty 

Penalize excessive queue lengths across the incoming approaches. 

This should encourage the agent to reduce congestion and distribute green time according to actual demand. 

Component 3: Emergency vehicle waiting-time penalty 

Introduce a significantly stronger waiting-time penalty for emergency vehicles. 

The agent must learn that unnecessary delays to emergency vehicles are especially undesirable. 

Reward implementation 

Design a mathematically consistent reward function incorporating: 

- Changes in accumulated normal vehicle waiting time. 

- Changes in accumulated emergency vehicle waiting time. 

- Queue length or average queue length over the decision interval. 

Use configurable reward weights. 

The emergency vehicle waiting-time penalty must be greater than the normal vehicle waiting-time penalty. 

Carefully normalize or scale the reward components so that their magnitudes are meaningful and training remains stable. 

Document the final reward equation, the meaning of each term, and the selected default weights. 

Avoid designing a reward function that minimizes emergency vehicle delays at the expense of causing severe gridlock for normal traffic. 

The reward weights should be adjustable for experimentation and tuning. 

## 9. DQN training system 

Modify the existing training pipeline to support emergency-aware DQN learning. 

The agent must be exposed to a range of traffic scenarios during training. 

### Training requirements 

- Train using low, moderate, and high traffic demand. 

- Include symmetric and asymmetric traffic distributions. 

- Generate emergency vehicles at the configured probability. 

- Include emergency vehicles approaching from different directions. 

- Use reproducible training seeds. 

- Use an appropriate exploration strategy, such as epsilon-greedy. 

- Retain experience replay. 

- Save training reward history. 

- Save relevant performance metrics per episode. 

- Implement an appropriate mechanism for saving and loading the trained model. 

- Support configurable training episodes and hyperparameters. 

If implementing a target network, provide configurable synchronization intervals. 

Training results should make it possible to evaluate whether the agent is improving over successive episodes. 

Save the best-performing model as well as the final model where appropriate. 

The training script must operate independently of the testing script. 

Do not use testing scenarios or testing seeds during training. 

## 10. Fixed-time traffic controller 

Develop a separate fixed-time traffic signal controller. 

It must operate using a predefined signal phase sequence and configurable green durations. 

Use the existing intersection geometry and the same signal safety constraints. 

The fixed-time controller must not make adaptive decisions using the DQN. 

However, it must share the same emergency vehicle detection and safe preemption mechanism as the DQN controller. 

This ensures that both controllers have equivalent emergency priority capabilities, allowing us to evaluate whether the learned traffic control policy improves overall performance. 

Keep all fixed-time durations and phase sequence settings configurable. 

## 11. Comparative testing framework 

This is another critical feature. 

We must be able to evaluate the fixed-time controller and trained DQN controller under EXACTLY THE SAME traffic scenarios. 

Implement a dedicated comparative testing framework. 

Testing procedure 

For every test scenario and random seed: 

1. Generate the traffic scenario once. 

2. Save its complete route file and scenario metadata. 

3. Run the fixed-time controller using that scenario. 

4. Run the trained DQN controller using the exact same scenario. 

5. Record the results from both simulations. 

6. Store the results in a structured format. 

7. Repeat this process for all testing seeds. 

The simulations must be conducted separately, not simultaneously, where necessary to avoid SUMO connection or port conflicts. 

Both controllers must use: 

- The same SUMO network. 

- The same vehicle IDs. 

- The same vehicle types and classifications. 

- The same vehicle departure times. 

- The same routes. 

- The same departure lanes. 

- The same departure speeds. 

- The same SUMO random seed. 

- The same simulation duration and post-demand clearance allowance. 

- The same simulation step length. 

The only primary difference should be the traffic signal control strategy. 

Ensure that the same pre-generated route file is used for both runs. Do not regenerate traffic between controller evaluations. 

Differences in actual vehicle movement caused by different signal decisions are expected and should not be artificially prevented. 

### Number of tests 

Conduct **10 paired testing runs per scenario** using different random seeds. 

Test all the following: 

1. Low demand, symmetric traffic. 

2. Moderate demand, symmetric traffic. 

3. High demand, symmetric traffic. 

4. Low demand, asymmetric traffic. 

5. Moderate demand, asymmetric traffic. 

6. High demand, asymmetric traffic. 

Use testing seeds that were not used during DQN training. 

This produces 60 paired comparisons across the six scenario categories. 

Make the number of runs configurable. 

## 12. Performance analytics and data collection 

Develop a dedicated metrics collection module. 

All performance metrics must be collected independently for the fixed-time and DQN controllers. 

It is particularly important that emergency vehicle statistics are measured separately from normal traffic statistics. 

### A. Normal traffic metrics 

#### Collect: 

- Average normal vehicle waiting time. 

- Total normal vehicle waiting time. 

- Average normal vehicle queue length. 

- Normal vehicle throughput. 

- Number of normal vehicles completing their journeys. 

### B. Emergency vehicle metrics 

#### Collect: 

- Number of emergency vehicles generated. 

- Number of emergency vehicles successfully completing their journeys. 

- Average emergency vehicle waiting time. 

- Total emergency vehicle waiting time. 

- Maximum emergency vehicle waiting time. 

- Emergency vehicle clearance time. 

### C. Overall traffic metrics 

#### Collect: 

- Average waiting time across all vehicles. 

- Total waiting time across all vehicles. 

- Average queue length across the entire intersection. 

- Average queue length for each individual approach. 

- Total number of vehicles completing their journeys. 

- Overall throughput. 

### Important measurement requirements 

Use a consistent waiting-time definition for both controllers. 

Track the accumulated waiting time of individual vehicles and classify their measurements as either normal or emergency. 

Do not mix emergency vehicle waiting times into normal-vehicle statistics. 

Calculate average emergency vehicle waiting time using emergency vehicles only. 

Define emergency vehicle clearance time consistently. For example, measure the time from when an emergency vehicle enters a configured detection zone on its incoming approach until it exits the intersection onto its outgoing edge. 

Configure the detection zone consistently for both controllers. 

Handle vehicles that have not completed their journeys by the end of a simulation consistently. Report unfinished trips and ensure incomplete measurements are not silently treated as completed trips. 

Where no emergency vehicles occur in an individual run, report the emergency-specific metrics as N/A rather than zero. 

Always record the actual number of emergency vehicles generated and evaluated alongside the emergency performance statistics. 

## 13. Statistical comparison and visualization 

Develop a comprehensive evaluation and visualization system. 

The output must clearly compare the fixed-time controller against the trained DQN controller. 

Required comparison graphs 

Generate publication-quality graphs using Matplotlib. 

At minimum, include: 

1. Average waiting time: fixed-time vs DQN. 

2. Average normal vehicle waiting time: fixed-time vs DQN. 

3. Average emergency vehicle waiting time: fixed-time vs DQN. 

4. Average queue length: fixed-time vs DQN. 

5. Queue length by approach. 

6. Normal vehicle throughput comparison. 

7. Emergency vehicle clearance time comparison. 

8. Training reward progression over episodes. 

9. Training average waiting time progression. 

- 10.Performance comparisons across low, moderate, and high demand. 

11.Performance comparisons across symmetric and asymmetric scenarios. 

Use suitable bar charts, line graphs, and error bars where appropriate. 

Do not combine unrelated metrics into misleading graphs. 

Include units on every axis. 

Clearly distinguish normal and emergency vehicle measurements. 

### Statistical summaries 

For the 10 repeated runs of each scenario, calculate: 

- Mean performance. 

- Standard deviation. 

- Where appropriate, 95% confidence intervals. 

- Paired performance differences between the two controllers. 

- Percentage improvement or deterioration. 

Use meaningful denominators when calculating percentage improvements, and handle zero or missing values correctly. 

Do not claim that DQN performs better unless the actual simulation results support that conclusion. 

### Data exports 

Save the raw results and summaries in CSV format. 

The results should include: 

- Individual simulation run results. 

- Scenario identifiers. 

- Random seeds. 

- Controller type. 

- Emergency vehicle counts. 

- Normal vehicle metrics. 

- Emergency vehicle metrics. 

- Overall performance metrics. 

Also generate a consolidated comparison CSV containing the aggregated results for all scenarios. 

Save graphs as high-resolution PNG files. 

The visualization script must be executable independently using previously generated CSV results. There should be no need to rerun SUMO simulations simply to regenerate graphs. 

## 14. Required project structure and files 

Organize the completed implementation into a clean and maintainable project structure. You may retain existing filenames where appropriate, but separate functionality logically. The final project should contain equivalent components to the following: 

Traffic-Light-Optimization/ │ ├── intersection/ 

- │├── Existing SUMO network files 

- │├── SUMO configuration files │└── Generated scenario route files │ 

├── models/ 

- │├── 

   - Saved trained DQN models 

│└── Model metadata │ ├── configs/ 

- │├── training_settings.ini 

- │├── testing_settings.ini 

- │└── scenario_settings.ini │ 

- ├── src/ 

- │├── generator.py 

- │├── model.py 

- │├── memory.py 

- │├── training_main.py 

- │├── training_simulation.py 

- │├── testing_main.py 

- │├── testing_simulation.py 

- │├── fixed_time_controller.py 

- │├── emergency_priority.py 

- │├── scenario_generator.py 

- │├── metrics_collector.py 

- │├── comparison_runner.py 

- │├── visualization.py │└── utils.py │ ├── results/ 

- │├── training/ 

- │├── raw/ 

- │├── summaries/ 

- │└── graphs/ 

│ 

- ├── tests/ 

- │├── test_scenario_generation.py 

- │├── test_emergency_priority.py 

- │├── test_signal_safety.py 

- │├── test_metrics.py 

- │└── test_comparison.py 

│ 

├── requirements.txt 

├── README.md 

└── main.py 

This is a suggested structure. You may modify it to fit the existing project architecture, but all required functionality must be included. 

Avoid duplicated code and unnecessary abstraction. 

## 15. Execution and usability 

The completed project must be easy to run. 

Provide separate execution commands for: 

1. Installing dependencies. 

2. Training the DQN agent. 

3. Testing the trained agent. 

4. Running the fixed-time controller. 

5. Running the paired comparative experiments. 

6. Generating graphs from previously collected results. 

Provide a main script or command-line interface to simplify the execution of common tasks. 

Support both SUMO GUI and non-GUI execution through configuration. 

The project should be compatible with a typical Windows Python environment, with appropriate SUMO installation and SUMO_HOME configuration instructions. Include other platform-specific instructions where practical. 

Provide a complete requirements.txt with compatible package versions. 

Avoid incompatible TensorFlow, TensorFlow-GPU, NumPy, and other dependency combinations. GPU acceleration should be optional, and CPU execution must remain supported. 

Do not hardcode absolute file paths. 

Make all relevant parameters configurable. 

## 16. Testing and validation 

Before considering the project complete, perform systematic validation. 

At minimum, verify: 

1. The original SUMO intersection loads successfully. 

2. Normal vehicles are generated and follow valid routes. 

3. Emergency vehicles are generated at the configured probability. 

4. Emergency vehicles can be reliably identified through TraCI. 

5. The expanded state representation is correct. 

6. The DQN model accepts the expanded state dimensions. 

7. Training executes and saves a usable model. 

8. The model can be loaded for testing. 

9. Emergency priority is activated when appropriate. 

- 10.Yellow and all-red transitions are enforced. 

- 11.Conflicting signal phases are never activated simultaneously. 

- 12.The fixed-time controller runs successfully. 

- 13.Both controllers can run against the same scenario files. 

- 14.Metrics are collected separately for normal and emergency vehicles. 

- 15.Results are exported correctly to CSV. 

- 16.Visualization scripts generate the required graphs. 

Create a small smoke-test configuration so that we can verify the complete system without having to execute the full training process. 

Include unit tests for critical components and at least one integration test using a short SUMO simulation. 

Do not claim that something has been tested successfully unless you have actually executed the test. 

Fix errors that arise during implementation rather than simply documenting them. 

## 17. Documentation 

Create a detailed README explaining: 

- Project purpose and objectives. 

- Original repository architecture. 

- Modifications introduced. 

- Emergency vehicle generation. 

- Expanded DQN state representation. 

- DQN architecture and training. 

- Reward function and its mathematical formulation. 

- Emergency priority mechanism. 

- Signal safety constraints. 

- Fixed-time baseline. 

- Traffic scenarios. 

- Experimental testing procedure. 

- Performance metrics. 

- Graph generation. 

- Installation instructions. 

- Execution commands. 

- Project directory structure. 

Include a clear explanation of how paired testing guarantees that both controllers receive identical traffic inputs. 

Document the final hyperparameters, traffic demand levels, emergency vehicle probability, signal timing configuration, reward weights, and random seeds. 

## 18. Implementation workflow and final deliverables 

Follow this workflow: 

#### **Phase 1 – Repository inspection** 

Inspect the complete original repository. Understand the network, phase mappings, DQN architecture, training pipeline, testing pipeline, and traffic generator. 

#### **Phase 2 – System design** 

Determine the necessary modifications and establish the final architecture before implementing them. 

#### **Phase 3 – Core implementation** 

Implement emergency vehicle generation, DQN state expansion, reward modifications, emergency detection, and safe signal priority. 

#### **Phase 4 – Baseline implementation** 

Implement the fixed-time controller using the same emergency priority and safety mechanisms. 

#### **Phase 5 – Training** 

Implement the complete multi-scenario DQN training pipeline. 

#### **Phase 6 – Testing and analytics** 

Implement the reproducible paired comparison system, metrics collection, CSV exports, statistical analysis, and graphs. 

#### **Phase 7 – Validation and documentation** 

Execute smoke tests, unit tests, integration tests, and validate all execution commands. 

### Final deliverables 

I expect: 

- All modified original files. 

- All newly created Python source files. 

- All required SUMO network and configuration files. 

- Training configuration files. 

- Testing configuration files. 

- Scenario generation functionality. 

- Emergency vehicle generation and identification. 

- Complete DQN training functionality. 

- Saved trained model and metadata once training has been executed. 

- Fixed-time baseline controller. 

- Paired comparative testing functionality. 

- Metrics collection functionality. 

- CSV export functionality. 

- Visualization and statistical analysis scripts. 

- Automated tests. 

- requirements.txt. 

- Complete README. 

### Final instructions 

Prioritize correctness, reproducibility, maintainability, and completeness. 

Do not sacrifice the existing network geometry or DQN architecture unnecessarily. 

Do not silently omit any feature specified in this prompt. 

Do not fabricate simulation results, training performance, or test outcomes. 

If a feature cannot be implemented or validated in the available environment, explain the exact limitation and provide the complete code needed to execute it in a properly configured environment. 

Most importantly, I need an integrated project where I can train the emergency-aware DQN agent, run the fixed-time controller and trained agent on identical traffic scenarios, collect separate normal and emergency vehicle statistics, and generate meaningful comparative graphs. 

Implement the project, not just a design proposal. 
