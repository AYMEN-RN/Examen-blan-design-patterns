package com.example.neuralnetwork.security;

import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Objects;
import java.util.Set;

/**
 * Contexte de securite <b>immutable</b> : utilisateur courant + roles.
 *
 * <p><b>Limite pedagogique :</b> il s'agit d'une authentification
 * <b>simulee</b>. Aucun mot de passe, aucun stockage d'utilisateurs, aucune
 * verification d'identite reelle : le contexte est construit par le code
 * appelant (tests, demonstration) et ne doit pas etre considere comme un
 * mecanisme de securite de production.
 */
public final class SecurityContext {

    private final String username;
    private final Set<String> roles;

    /**
     * @param username nom de l'utilisateur (non null, non vide)
     * @param roles    roles accordes (non null ; peut etre vide pour un
     *                 utilisateur authentifie sans privilege)
     */
    public SecurityContext(String username, Collection<String> roles) {
        this.username = requireText(username, "username");
        Objects.requireNonNull(roles, "roles ne peut pas etre null");
        LinkedHashSet<String> copy = new LinkedHashSet<>();
        for (String role : roles) {
            copy.add(requireText(role, "role"));
        }
        this.roles = Collections.unmodifiableSet(copy);
    }

    private static String requireText(String value, String field) {
        Objects.requireNonNull(value, field + " ne peut pas etre null");
        if (value.isBlank()) {
            throw new IllegalArgumentException(field + " ne peut pas etre vide");
        }
        return value;
    }

    /** @return nom de l'utilisateur authentifie */
    public String username() {
        return username;
    }

    /** @return roles accordes (ensemble non modifiable) */
    public Set<String> roles() {
        return roles;
    }

    /**
     * @param role role recherche (comparaison sensible a la casse)
     * @return true si l'utilisateur possede ce role
     */
    public boolean hasRole(String role) {
        return role != null && roles.contains(role);
    }

    /**
     * @param allowed roles autorises
     * @return true si l'utilisateur possede au moins un de ces roles
     */
    public boolean hasAnyRole(String... allowed) {
        Objects.requireNonNull(allowed, "allowed ne peut pas etre null");
        for (String role : allowed) {
            if (hasRole(role)) {
                return true;
            }
        }
        return false;
    }

    @Override
    public String toString() {
        return "SecurityContext{username='" + username + "', roles=" + roles + "}";
    }
}
