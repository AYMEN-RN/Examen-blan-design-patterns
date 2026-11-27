package com.example.neuralnetwork.activation;

import com.example.neuralnetwork.connection.Connection;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.neuron.Neuron;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pattern Strategy : famille d'activations interchangeables. Le neurone ne
 * depend que de l'abstraction {@link ActivationFunction}.
 */
class ActivationStrategyTest {

    // ---- famille interchangeable ----
    @Test
    void familyIsInterchangeable() {
        List<ActivationFunction> family = List.of(
                new IdentityActivation(), new SigmoidActivation(), new ReLUActivation());
        double x = 2.0;
        // chaque implementation est une ActivationFunction ; appliquee sans modifier le neurone
        for (ActivationFunction activation : family) {
            assertDoesNotThrow(() -> activation.apply(x));
        }
    }

    // ---- chaque Neuron peut utiliser une fonction differente ----
    @Test
    void eachNeuronCanUseADifferentActivation() {
        Neuron identity = new Neuron("id", 0.0, new IdentityActivation());
        Neuron sigmoid = new Neuron("sig", 0.0, new SigmoidActivation());
        Neuron relu = new Neuron("relu", 0.0, new ReLUActivation());

        for (Neuron n : List.of(identity, sigmoid, relu)) {
            n.setBias(2.0);
            n.propagate(); // pas de connexion entrante -> S = b = 2.0
        }

        assertEquals(2.0, identity.output(), 1e-9);                 // identite : 2
        assertEquals(1.0 / (1.0 + Math.exp(-2.0)), sigmoid.output(), 1e-9); // sigmoide(2)
        assertEquals(2.0, relu.output(), 1e-9);                     // relu(2)=2
    }

    @Test
    void reluAndIdentityDifferOnNegativeSum() {
        Neuron identity = new Neuron("id", -3.0, new IdentityActivation());
        Neuron relu = new Neuron("relu", -3.0, new ReLUActivation());
        identity.propagate();
        relu.propagate();
        assertEquals(-3.0, identity.output(), 1e-9);
        assertEquals(0.0, relu.output(), 1e-9);
    }

    // ---- changement dynamique ----
    @Test
    void activationCanBeChangedDynamicallyAtRuntime() {
        Neuron n = new Neuron("n", 1.0, new IdentityActivation());
        // aucune connexion entrante -> S = biais = 1.0 constant

        n.setActivation(new IdentityActivation());
        n.propagate();
        assertEquals(1.0, n.output(), 1e-9);

        n.setActivation(new SigmoidActivation());
        n.propagate();
        assertEquals(1.0 / (1.0 + Math.exp(-1.0)), n.output(), 1e-9);

        n.setActivation(new ReLUActivation());
        n.propagate();
        assertEquals(1.0, n.output(), 1e-9);

        n.setActivation(new IdentityActivation());
        n.propagate();
        assertEquals(1.0, n.output(), 1e-9);
    }

    @Test
    void dynamicChangeAffectsWeightedSumPropagation() {
        Neuron source = new Neuron("s");
        Neuron n = new Neuron("n", 0.0, new IdentityActivation());
        source.setOutput(4.0);
        new Connection(source, n, 0.5); // S = 4*0.5 + 0 = 2.0

        n.propagate();
        assertEquals(2.0, n.output(), 1e-9); // identite(2)=2

        n.setActivation(new SigmoidActivation());
        n.propagate();
        assertEquals(1.0 / (1.0 + Math.exp(-2.0)), n.output(), 1e-9); // sigmoide(2)

        n.setActivation(new ReLUActivation());
        n.propagate();
        assertEquals(2.0, n.output(), 1e-9); // relu(2)=2
    }

    @Test
    void reluClampsNegativeWeightedSumWhileIdentityKeepsIt() {
        Neuron source = new Neuron("s");
        source.setOutput(1.0);

        Neuron identity = new Neuron("id", -5.0, new IdentityActivation());
        Neuron relu = new Neuron("relu", -5.0, new ReLUActivation());
        new Connection(source, identity, 0.5); // S = 0.5 - 5 = -4.5
        new Connection(source, relu, 0.5);

        identity.propagate();
        relu.propagate();
        assertEquals(-4.5, identity.output(), 1e-9);
        assertEquals(0.0, relu.output(), 1e-9);
    }

    // ---- ouverture/fermeture : strategie custom sans toucher Neuron ----
    @Test
    void customStrategyCanBePluggedWithoutModifyingNeuron() {
        ActivationFunction square = x -> x * x;                 // implementation custom
        Neuron n = new Neuron("n", 3.0, square);
        n.propagate();
        assertEquals(9.0, n.output(), 1e-9);                    // 3^2
    }

    @Test
    void customStepStrategy() {
        ActivationFunction step = x -> x > 0.0 ? 1.0 : 0.0;     // Heaviside custom (sans Adapter, Phase 3)
        Neuron positive = new Neuron("p", 0.1, step);
        Neuron negative = new Neuron("n", -0.1, step);
        positive.propagate();
        negative.propagate();
        assertEquals(1.0, positive.output(), 1e-9);
        assertEquals(0.0, negative.output(), 1e-9);
    }

    // ---- propagation avant coherente avec la strategie par neurone ----
    @Test
    void networkPropagationUsesPerNeuronStrategy() {
        NeuralNetwork net = NeuralNetwork.fullyConnected(1, 1, 1); // 1-1-1, poids 0.5, identite
        net.train(new double[][]{{1.0}}, new double[][]{{1.0}});    // Phase 4 : predict exige Trained

        // entree [1] -> hidden S=0.5 ; output (identite) S=0.5*0.5=0.25
        assertArrayEquals(new double[]{0.25}, net.predict(new double[]{1.0}), 1e-9);

        // changer dynamiquement la strategie de la couche de sortie
        net.outputLayer().neurons().get(0).setActivation(new SigmoidActivation());
        // output sigmoide(0.5) ; hidden reste identite
        double expectedHidden = 0.5; // 1*0.5
        double expectedOut = 1.0 / (1.0 + Math.exp(-(expectedHidden * 0.5)));
        assertArrayEquals(new double[]{expectedOut}, net.predict(new double[]{1.0}), 1e-9);
    }
}
