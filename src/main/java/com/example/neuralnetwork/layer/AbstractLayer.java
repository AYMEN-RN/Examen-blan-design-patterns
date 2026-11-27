package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.activation.ActivationFunction;
import com.example.neuralnetwork.activation.IdentityActivation;
import com.example.neuralnetwork.neuron.Neuron;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Base commune aux couches : porte un nom et une liste de {@link Neuron}s.
 *
 * <p>Implemente {@link #forward()} par defaut : chaque neurone propage.
 * La couche d'entree surcharge ce comportement.
 */
public abstract class AbstractLayer implements Layer {

    private final String name;
    private final List<Neuron> neurons;

    /**
     * @param name       nom de la couche (non null)
     * @param size       nombre de neurones (&gt;= 1)
     * @param activation fonction d'activation appliquee a chaque neurone
     */
    protected AbstractLayer(String name, int size, ActivationFunction activation) {
        this.name = Objects.requireNonNull(name, "name ne peut pas etre null");
        if (size < 1) {
            throw new IllegalArgumentException("size doit etre >= 1 : " + size);
        }
        Objects.requireNonNull(activation, "activation ne peut pas etre null");
        this.neurons = new ArrayList<>(size);
        for (int i = 0; i < size; i++) {
            neurons.add(new Neuron(name + "#" + i, 0.0, activation));
        }
    }

    @Override
    public String name() {
        return name;
    }

    @Override
    public int size() {
        return neurons.size();
    }

    @Override
    public List<Neuron> neurons() {
        return Collections.unmodifiableList(neurons);
    }

    @Override
    public double[] outputs() {
        double[] out = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            out[i] = neurons.get(i).output();
        }
        return out;
    }

    @Override
    public double[] forward() {
        for (Neuron neuron : neurons) {
            neuron.propagate();
        }
        return outputs();
    }

    /** @return activation par defaut (identite) */
    protected static ActivationFunction defaultActivation() {
        return new IdentityActivation();
    }

    @Override
    public String toString() {
        return getClass().getSimpleName() + "{name=" + name + ", size=" + size() + "}";
    }
}
