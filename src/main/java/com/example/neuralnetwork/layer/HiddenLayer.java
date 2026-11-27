package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.activation.ActivationFunction;

/**
 * Couche cachee : neurones entierement connectes a la couche precedente,
 * somme ponderee + biais + activation.
 */
public class HiddenLayer extends AbstractLayer {

    public HiddenLayer(String name, int size) {
        super(name, size, defaultActivation());
    }

    public HiddenLayer(String name, int size, ActivationFunction activation) {
        super(name, size, activation);
    }
}
